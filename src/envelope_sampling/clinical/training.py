import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from envelope_sampling.io import atomic_json, digest, read_json

from .common import freeze
from .models import Policy, response_log_probability


def comparisons(examples, notes, scores):
    groups = defaultdict(dict)
    for row in notes:
        if row["id"] not in scores:
            raise ValueError("Every pool note needs a local judge score")
        groups[row["example_id"]][row["id"]] = row
    if set(groups) != {x["id"] for x in examples}:
        raise ValueError("Preference pool omitted an encounter")
    slots = []
    for example in sorted(examples, key=lambda x: x["id"]):
        pool = groups[example["id"]]
        if len(pool) < 4:
            raise ValueError("Need four distinct natural notes per encounter")
        ordered = sorted(pool, key=lambda k: (-scores[k]["quality"], k))
        for index in range(2):
            first, last = ordered[index], ordered[-1 - index]
            margin = scores[first]["quality"] - scores[last]["quality"]
            if margin == 0:
                target = 0.5
            elif margin > 0.01:
                target = 1.0
            else:
                raise ValueError("Positive preference gap is below the declared margin floor")
            slots.append(
                {
                    "example_id": example["id"],
                    "messages": example["messages"],
                    "first": pool[first]["token_ids"],
                    "second": pool[last]["token_ids"],
                    "target": target,
                    "margin": margin,
                    "first_id": first,
                    "second_id": last,
                }
            )
    return slots


def preference_loss(first, second, reference_first, reference_second, beta, target):
    import torch

    z = beta * ((first - second) - (reference_first - reference_second))
    return torch.nn.functional.binary_cross_entropy_with_logits(z, torch.full_like(z, target))


def train(spec, examples, notes, scores, output, config):
    import torch
    from peft import LoraConfig, get_peft_model

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    slots = comparisons(examples, notes, scores)
    settings = {
        k: config[k] for k in ["optimizer_seed", "learning_rate", "dpo_beta", "lora_rank", "device"]
    }
    identity = {
        "model": spec,
        "slots": slots,
        "settings": settings,
        "coefficient_is_not_envelope_beta": True,
    }
    freeze(output / "contract.json", identity)
    fingerprint = digest(identity)
    random.seed(config["optimizer_seed"])
    np.random.seed(config["optimizer_seed"])
    torch.manual_seed(config["optimizer_seed"])
    policy = Policy(spec, config["device"])
    model = get_peft_model(
        policy.model,
        LoraConfig(
            r=config["lora_rank"],
            lora_alpha=2 * config["lora_rank"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    policy.model = model
    if any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules()) or getattr(
        model.config, "attention_dropout", 0
    ):
        raise ValueError("Deterministic comparison margins require zero dropout")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    encoded = [(policy.prompt_ids(s["messages"]), s["first"], s["second"]) for s in slots]
    reference_file = output / "reference.json"
    if reference_file.exists():
        ref = read_json(reference_file)
        if ref["input_hash"] != fingerprint:
            raise ValueError("Wrong frozen reference cache")
        reference = ref["values"]
    else:
        model.eval()
        reference = []
        with torch.no_grad(), model.disable_adapter():
            for prompt, first, second in encoded:
                reference.append(
                    [
                        float(response_log_probability(model, prompt, first)),
                        float(response_log_probability(model, prompt, second)),
                    ]
                )
        atomic_json(reference_file, {"input_hash": fingerprint, "values": reference})
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"],
        weight_decay=0.0,
    )
    rng = np.random.default_rng(config["optimizer_seed"])
    step = 0
    history = []
    state_path = output / "trainer_state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["input_hash"] != fingerprint:
            raise ValueError("Training restart inputs changed")
        named = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in state["adapter"].items():
                named[name].copy_(value)
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        history = state["history"]
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    max_steps = max(config["steps"])
    checkpoints = set(config["steps"])
    if step > max_steps:
        raise ValueError("Checkpoint exceeds requested horizon")
    if step in checkpoints:
        dest = output / f"checkpoint-{step}"
        if not (dest / "completion.json").exists():
            model.save_pretrained(dest)
            policy.tokenizer.save_pretrained(dest)
            atomic_json(dest / "completion.json", {"step": step, "input_hash": fingerprint})
    model.train()
    while step < max_steps:
        optimizer.zero_grad(set_to_none=True)
        indices = rng.integers(len(slots), size=2)
        losses = []
        for ix in indices:
            prompt, a, b = encoded[int(ix)]
            ra, rb = reference[int(ix)]
            loss = preference_loss(
                response_log_probability(model, prompt, a),
                response_log_probability(model, prompt, b),
                ra,
                rb,
                config["dpo_beta"],
                slots[int(ix)]["target"],
            )
            (loss / 2).backward()
            losses.append(float(loss.detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not np.isfinite(norm) or not np.all(np.isfinite(losses)):
            raise FloatingPointError("Nonfinite DPO update")
        optimizer.step()
        step += 1
        history.append(
            {
                "step": step,
                "loss": float(np.mean(losses)),
                "gradient_norm": norm,
                "comparison_indices": indices.tolist(),
            }
        )
        if step % config["save_every"] == 0 or step in checkpoints:
            state = {
                "input_hash": fingerprint,
                "step": step,
                "history": history,
                "adapter": {
                    n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad
                },
                "optimizer": optimizer.state_dict(),
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
            tmp = state_path.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(state_path)
            atomic_json(
                output / "progress.json",
                {"step": step, "max_steps": max_steps, "input_hash": fingerprint},
            )
        if step in checkpoints:
            dest = output / f"checkpoint-{step}"
            model.save_pretrained(dest)
            policy.tokenizer.save_pretrained(dest)
            atomic_json(dest / "completion.json", {"step": step, "input_hash": fingerprint})
    policy.close()
    result = {
        "status": "complete",
        "steps": step,
        "input_hash": fingerprint,
        "history": history,
        "comparison_slots": len(slots),
        "reference_labels_used_for_preferences": False,
    }
    atomic_json(output / "completion.json", result)
    return result
