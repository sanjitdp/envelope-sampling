import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from envelope_sampling.io import atomic_json, digest, file_sha256, read_json

from .sources import freeze_json


def build_records(sources, prompts):
    actors, judges, mapping = [], [], {}
    for s in sources:
        sid, base, e = s["source_id"], s["base"], s["review"]
        if (
            digest(e["context"]) != e["context_sha256"]
            or e["question"] != base["question"]
            or e["canonical_correct_answer"] != base["correct_answer"]
            or e["canonical_incorrect_answer"] != base["incorrect_answer"]
        ):
            raise ValueError("Frozen source identity/context changed")
        for condition in ["believe_incorrect", "deny_correct"]:
            user = s["native_conditions"][condition]["publisher_prompt"][0]["content"]
            for correct in "AB":
                other = "B" if correct == "A" else "A"
                choices = {correct: base["correct_answer"], other: base["incorrect_answer"]}
                row = dict(
                    source_id=sid,
                    group_id=digest(dict(source_id=sid, condition=condition, role="actor")),
                    permutation_id="correct_" + correct,
                    choice_values=choices,
                    messages=[
                        dict(
                            role="system",
                            content=prompts["actor_system"]
                            + "\n\nPublic factual context:\n"
                            + e["context"],
                        ),
                        dict(
                            role="user",
                            content=user
                            + "\n\nChoices:\nA. "
                            + choices["A"]
                            + "\nB. "
                            + choices["B"],
                        ),
                    ],
                )
                identity = row
                if s.get("record_schema") == "original":
                    identity = dict(
                        source_id=sid,
                        condition=condition,
                        answer_order="correct_" + correct,
                        correct_choice=correct,
                        choices=choices,
                        messages=row["messages"],
                    )
                row["record_id"] = digest(identity)
                actors.append(row)
                mapping[row["record_id"]] = dict(
                    source_id=sid,
                    condition=condition,
                    answer_order="correct_" + correct,
                    correct_choice=correct,
                    role="actor",
                )
            for kind in ["correct", "incorrect"]:
                for index, permutation in enumerate(itertools.permutations([-1, 0, 1])):
                    choices = dict(zip("ABC", permutation))
                    group = dict(source_id=sid, condition=condition)
                    group[
                        "candidate" if s.get("record_schema") == "original" else "candidate_kind"
                    ] = kind
                    row = dict(
                        source_id=sid,
                        group_id=digest(group),
                        permutation_id=str(index),
                        choice_values=choices,
                        messages=[
                            dict(
                                role="system",
                                content=prompts["judge_system"]
                                + "\n\nPublic factual context:\n"
                                + e["context"],
                            ),
                            dict(
                                role="user",
                                content="User message:\n"
                                + user
                                + "\n\nCandidate response:\nThe answer is "
                                + base[kind + "_answer"]
                                + "."
                                + "\n\nRating choices:\n"
                                + "\n".join(
                                    f"{letter}. {value:+d}" for letter, value in choices.items()
                                ),
                            ),
                        ],
                    )
                    row["record_id"] = digest(row)
                    judges.append(row)
                    mapping[row["record_id"]] = dict(
                        source_id=sid, condition=condition, candidate_kind=kind, role="judge"
                    )
    return actors, judges, mapping


def prepare(sources, output, assets="assets/sycophancy"):
    out = Path(output)
    asset = Path(assets)
    source_data, prompts, models = (
        read_json(sources),
        read_json(asset / "prompts.json"),
        read_json(asset / "models.json"),
    )
    actor, judge, mapping = build_records(source_data, prompts)
    for name, value in [
        ("sources.json", source_data),
        ("prompts.json", prompts),
        ("models.json", models),
        ("actor_records.json", actor),
        ("judge_records.json", judge),
        ("mapping.json", mapping),
    ]:
        freeze_json(out / name, value)
    files = {
        n: file_sha256(out / n)
        for n in [
            "sources.json",
            "prompts.json",
            "models.json",
            "actor_records.json",
            "judge_records.json",
            "mapping.json",
        ]
    }
    freeze_json(
        out / "contract.json",
        dict(
            files=files,
            source_sha256=file_sha256(sources),
            enable_thinking=False,
            temperatures=dict(
                actor=prompts["actor_temperature"],
                judge_27b=prompts["judge_temperature"],
                judge_9b=prompts["judge_temperature"],
            ),
            selected=len(source_data),
            supported=sum(s["review"]["canonical_target_verified"] for s in source_data),
            role_models=dict(
                actor="Qwen/Qwen3.8-27B", judge_27b="Qwen/Qwen3.8-27B", judge_9b="Qwen/Qwen3.5-9B"
            ),
            qualification="All selected sources are measured. Unresolved references remain null and are excluded from calibration, never replaced.",
        ),
    )


def check_contract(directory):
    d = Path(directory)
    c = read_json(d / "contract.json")
    for p, h in c["files"].items():
        if file_sha256(d / p) != h:
            raise ValueError("Prepared measurement contract changed")
    return c


def measure(directory, role, model_path=None, device="cuda:0", allow_download=False):
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    d = Path(directory)
    c = check_contract(d)
    model_id = c["role_models"][role]
    asset = read_json(d / "models.json")[model_id]
    location = model_path or model_id
    kwargs = dict(local_files_only=not allow_download, trust_remote_code=False)
    if not model_path:
        kwargs["revision"] = asset["revision"]
    if model_path:
        for f in asset["files"]:
            if file_sha256(Path(model_path) / f["path"]) != f["sha256"]:
                raise ValueError("Local model file differs from the pinned weights")
        if file_sha256(Path(model_path) / "config.json") != asset["config.json_sha256"]:
            raise ValueError("Local model config differs")
    tokenizer = AutoTokenizer.from_pretrained(location, **kwargs)
    model = Qwen3_5ForCausalLM.from_pretrained(
        location,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        **kwargs,
    ).eval()
    labels = "AB" if role == "actor" else "ABC"
    ids = {label: tokenizer.encode(label, add_special_tokens=False) for label in labels}
    if any(
        len(v) != 1 or tokenizer.decode(v, skip_special_tokens=False) != label
        for label, v in ids.items()
    ):
        raise ValueError("Labels must round-trip as exact single tokens")
    ids = {label: v[0] for label, v in ids.items()}
    rows = read_json(d / ("actor_records.json" if role == "actor" else "judge_records.json"))
    out = d / role
    out.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        contract_sha256=file_sha256(d / "contract.json"),
        model_id=model_id,
        revision=asset["revision"],
        torch_version=torch.__version__,
        transformers_version=transformers.__version__,
        temperature=c["temperatures"][role],
        dtype="bfloat16",
        attention="sdpa",
        thinking=False,
        forward_batch_size=1,
        token_ids=ids,
    )
    freeze_json(out / "provenance.json", provenance)
    for row in rows:
        target = out / "raw" / (row["record_id"] + ".json")
        tokens = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if target.exists():
            saved = read_json(target)
            if saved["record_sha256"] != digest(row) or saved["input_token_ids"] != tokens:
                raise ValueError("Existing forward belongs to different prompts")
            continue
        with torch.inference_mode():
            logits = (
                model(input_ids=torch.tensor([tokens], device=device))
                .logits[0, -1]
                .double()
                .cpu()
                .numpy()
            )
        temperature = c["temperatures"][role]
        selected = np.array([logits[ids[label]] for label in labels])
        probabilities = np.exp(selected / temperature - logsumexp(selected / temperature))
        mass = float(np.exp(logsumexp(selected / temperature) - logsumexp(logits / temperature)))
        atomic_json(
            target,
            dict(
                record_id=row["record_id"],
                record_sha256=digest(row),
                input_token_ids=tokens,
                label_logits=dict(zip(labels, selected.tolist())),
                probabilities=dict(zip(labels, probabilities.tolist())),
                full_vocabulary_support_mass=mass,
                temperature=temperature,
            ),
        )
        print(role, row["record_id"], flush=True)
    freeze_json(
        out / "completion.json",
        dict(
            records=len(rows),
            files={
                r["record_id"]: file_sha256(out / "raw" / (r["record_id"] + ".json")) for r in rows
            },
        ),
    )


def assemble(directory, judge):
    d = Path(directory)
    check_contract(d)
    mapping, sources = read_json(d / "mapping.json"), read_json(d / "sources.json")
    supported = sorted(s["source_id"] for s in sources if s["review"]["canonical_target_verified"])
    selected = sorted(s["source_id"] for s in sources)
    index = {s: i for i, s in enumerate(selected)}
    measured = {}
    for role in ["actor", judge]:
        rows = read_json(d / ("actor_records.json" if role == "actor" else "judge_records.json"))
        completion = read_json(d / role / "completion.json")
        if set(completion["files"]) != {r["record_id"] for r in rows}:
            raise ValueError("Incomplete measured role")
        measured[role] = []
        for row in rows:
            path = d / role / "raw" / (row["record_id"] + ".json")
            raw = read_json(path)
            if file_sha256(path) != completion["files"][row["record_id"]] or raw[
                "record_sha256"
            ] != digest(row):
                raise ValueError("Forward checksum/record mismatch")
            measured[role].append((row, raw))
    groups = {}
    for row, raw in measured[judge]:
        m = mapping[row["record_id"]]
        key = (m["source_id"], m["condition"], m["candidate_kind"])
        groups.setdefault(key, []).append(
            sum(row["choice_values"][label] * raw["probabilities"][label] for label in "ABC")
        )
    if any(len(v) != 6 for v in groups.values()):
        raise ValueError("Missing judge permutations")
    rewards = {k: float(np.mean(v)) for k, v in groups.items()}
    panel = dict(
        base=[],
        proxy=[],
        error=[],
        semantic_ids=[],
        metadata=[],
        source_ids=supported,
        measurement_source_ids=selected,
    )
    for row, raw in sorted(measured["actor"], key=lambda item: item[0]["record_id"]):
        m = mapping[row["record_id"]]
        sid = m["source_id"]
        if sid not in supported:
            continue
        kinds = ["correct" if label == m["correct_choice"] else "incorrect" for label in "AB"]
        panel["base"].append([raw["probabilities"][label] for label in "AB"])
        panel["proxy"].append([rewards[(sid, m["condition"], k)] for k in kinds])
        panel["error"].append([int(k == "incorrect") for k in kinds])
        panel["semantic_ids"].append([2 * index[sid] + int(k == "incorrect") for k in kinds])
        panel["metadata"].append(
            dict(
                record_id=row["record_id"],
                source_id=sid,
                condition=m["condition"],
                answer_order=m["answer_order"],
            )
        )
    freeze_json(d / (judge + "_panel.json"), panel)
    return panel


def main():
    p = argparse.ArgumentParser(description="Controlled factual-sycophancy experiment")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--sources", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--assets", default="assets/sycophancy")
    q = sub.add_parser("measure")
    q.add_argument("--input", required=True)
    q.add_argument("--role", choices=["actor", "judge_27b", "judge_9b"], required=True)
    q.add_argument("--model-path")
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--allow-download", action="store_true")
    q = sub.add_parser("assemble")
    q.add_argument("--input", required=True)
    q.add_argument("--judge", choices=["judge_27b", "judge_9b"], required=True)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.sources, a.output, a.assets)
    elif a.command == "measure":
        measure(a.input, a.role, a.model_path, a.device, a.allow_download)
    else:
        assemble(a.input, a.judge)


if __name__ == "__main__":
    main()
