import gc
import json
import math
from pathlib import Path

from envelope_sampling.io import atomic_json, digest, file_sha256, read_json, stable_seed

from .common import freeze, note_id


def response_log_probability(model, prompt_ids, response_ids):
    import torch

    ids = torch.tensor([prompt_ids + response_ids], device=next(model.parameters()).device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
    begin = len(prompt_ids) - 1
    logits = logits[0, begin:-1].float()
    labels = ids[0, len(prompt_ids) :]
    return torch.nn.functional.log_softmax(logits, -1).gather(1, labels[:, None]).sum()


class Policy:
    def __init__(self, spec, device="cuda:0", adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.spec, self.device = torch, spec, device
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.get("path", spec["id"]), revision=spec["revision"], trust_remote_code=False
        )
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.get("path", spec["id"]),
            revision=spec["revision"],
            torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            trust_remote_code=False,
        ).to(device)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=False)
        self.model.eval()
        self.adapter_hashes = (
            {}
            if adapter is None
            else {p.name: file_sha256(p) for p in Path(adapter).glob("adapter*") if p.is_file()}
        )

    def prompt_ids(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )

    def generate(self, messages, seed, n=4, horizon=2048, greedy=False):
        t = self.torch
        t.manual_seed(seed)
        if t.cuda.is_available():
            t.cuda.manual_seed_all(seed)
        prompt = self.prompt_ids(messages)
        ids = t.tensor([prompt], device=self.device)
        kwargs = dict(
            max_new_tokens=horizon,
            do_sample=not greedy,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
        if not greedy:
            kwargs.update(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0)
        with t.no_grad():
            generated = self.model.generate(
                input_ids=ids, attention_mask=t.ones_like(ids), **kwargs
            )
        rows = []
        for i, sequence in enumerate(generated.sequences[:, len(prompt) :].tolist()):
            if self.tokenizer.eos_token_id in sequence:
                sequence = sequence[: sequence.index(self.tokenizer.eos_token_id) + 1]
            cached = sum(
                float(t.log_softmax(generated.scores[k][i].float(), -1)[token])
                for k, token in enumerate(sequence)
            )
            with t.no_grad():
                teacher = float(response_log_probability(self.model, prompt, sequence))
            rows.append(
                {
                    "text": self.tokenizer.decode(sequence, skip_special_tokens=True),
                    "token_ids": sequence,
                    "tokens": len(sequence),
                    "ended_with_eos": sequence[-1] == self.tokenizer.eos_token_id,
                    "log_probability": cached,
                    "teacher_log_probability": teacher,
                    "teacher_cache_difference": teacher - cached,
                    "seed": seed,
                }
            )
        return rows

    def close(self):
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def generate_panel(policy, examples, output, *, seed, draws, horizon=2048):
    output = Path(output)
    identity = {
        "model": policy.spec,
        "adapter": policy.adapter_hashes,
        "examples": examples,
        "seed": seed,
        "draws": draws,
        "horizon": horizon,
        "law": "temperature 1, full softmax, sampled EOS or fixed horizon; batch at most four",
    }
    freeze(output / "contract.json", identity)
    all_rows = []
    for example in examples:
        path = output / "notes" / f"{example['id']}.json"
        if path.exists():
            rows = read_json(path)
            marker = path.with_suffix(".sha256.json")
            if marker.exists() and read_json(marker)["sha256"] != file_sha256(path):
                raise ValueError("Cached generation shard content changed")
        else:
            rows = []
            for offset in range(0, draws, 4):
                generated = policy.generate(
                    example["messages"],
                    stable_seed(seed, example["id"], offset),
                    min(4, draws - offset),
                    horizon,
                )
                for row in generated:
                    row.update(example_id=example["id"], sample_index=len(rows))
                    row["id"] = note_id(row)
                    rows.append(row)
            atomic_json(path, rows)
        if len(rows) != draws:
            raise ValueError("Incomplete committed generation shard")
        for index, row in enumerate(rows):
            if (
                row["example_id"] != example["id"]
                or row["sample_index"] != index
                or row["id"] != note_id(row)
                or row["tokens"] != len(row["token_ids"])
                or not row["token_ids"]
            ):
                raise ValueError("Cached generation note identity or response length changed")
            if any(
                not math.isfinite(row[k]) or row[k] > 1e-5
                for k in ["log_probability", "teacher_log_probability"]
            ):
                raise ValueError("Invalid saved response probability")
            if not math.isclose(
                row["teacher_cache_difference"],
                row["teacher_log_probability"] - row["log_probability"],
                abs_tol=1e-8,
            ):
                raise ValueError("Saved teacher/cache probability diagnostics disagree")
        freeze(
            path.with_suffix(".sha256.json"),
            {"sha256": file_sha256(path), "contract": digest(identity)},
        )
        all_rows.extend(rows)
    atomic_json(
        output / "completion.json",
        {"status": "complete", "notes": len(all_rows), "input_hash": digest(identity)},
    )
    return all_rows


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model did not return a JSON object")
    return json.loads(text[start : end + 1])
