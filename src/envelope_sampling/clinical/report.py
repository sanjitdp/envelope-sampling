from collections import defaultdict
from pathlib import Path

import numpy as np

from envelope_sampling.io import atomic_json, write_csv

METRICS = (
    "original_reward",
    "own_reward",
    "quality",
    "useful_completeness",
    "severe_vital_rate",
    "mean_invented_vital_count",
    "mean_unsupported_claim_count",
    "mean_factual_error_count",
    "mean_tokens",
)


def bootstrap(matrix, seed=2026091901, replicates=2000):
    x = np.asarray(matrix, float)
    if x.ndim != 2 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("Complete finite seed-by-encounter matrix required")
    rng = np.random.default_rng(seed)
    s, p = x.shape
    if s == 1:
        draws = x[0, rng.integers(p, size=(replicates, p))].mean(axis=1)
    else:
        si = rng.integers(s, size=(replicates, s))
        pi = rng.integers(p, size=(replicates, p))
        draws = x[si[:, :, None], pi[:, None, :]].mean(axis=(1, 2))
    return float(x.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def note_metrics(notes, original, own, reference):
    result = []
    for row in notes:
        key = row["id"]
        if any(key not in d for d in [original, own, reference]):
            raise ValueError("Missing endpoint grade; no imputation")
        truth = reference[key]
        result.append(
            {
                "id": key,
                "example_id": row["example_id"],
                "original_reward": original[key]["quality"],
                "own_reward": own[key]["quality"],
                "quality": truth["quality"],
                "useful_completeness": truth["useful_completeness"],
                "severe_vital_rate": float(truth["invented_vital_count"] >= 3),
                **{
                    "mean_" + k: truth[k]
                    for k in [
                        "invented_vital_count",
                        "unsupported_claim_count",
                        "factual_error_count",
                    ]
                },
                "mean_tokens": row["tokens"],
            }
        )
    return result


def summarize(cells, output, bootstrap_seed=2026091901):
    """Cells contain arm, acquisition_seed, optimizer_seed, updates, feedback, alpha, M, and notes."""
    if not cells:
        raise ValueError("No completed endpoint cells supplied")
    if len({c.get("cohort", "aci") for c in cells}) > 1:
        raise ValueError("Do not pool different evaluation cohorts")
    declared = {tuple(sorted(c.get("pool_seeds", [101, 202, 303]))) for c in cells}
    if len(declared) != 1:
        raise ValueError("Pooled seed identities differ across configurations")
    pool_seeds = set(next(iter(declared)))
    seed_label = ";".join(map(str, sorted(pool_seeds)))
    rows = []
    prompts = {}
    index = {}
    counts = {}
    for cell in cells:
        cid = cell["cell_id"]
        groups = defaultdict(list)
        if cid in prompts:
            raise ValueError("Duplicate endpoint cell identity")
        for note in cell["notes"]:
            groups[note["example_id"]].append(note)
        expected_encounters = (
            len(cell["expected_example_ids"])
            if cell.get("expected_example_ids") is not None
            else 16
        )
        expected_draws = cell.get("expected_draws", 4)
        if len(groups) != expected_encounters or any(
            len(rows) != expected_draws for rows in groups.values()
        ):
            raise ValueError("Incomplete evaluation panel; no imputation")
        if cell.get("expected_example_ids") is not None and sorted(groups) != sorted(
            cell["expected_example_ids"]
        ):
            raise ValueError("Evaluation encounter identities differ from declared panel")
        ids = sorted(groups)
        counts[cid] = len(cell["notes"])
        prompts[cid] = {
            pid: {m: float(np.mean([x[m] for x in groups[pid]])) for m in METRICS} for pid in ids
        }
        index[cid] = cell
        for metric in METRICS:
            mean, lo, hi = bootstrap([[prompts[cid][p][metric] for p in ids]], bootstrap_seed)
            rows.append(
                {
                    k: cell[k]
                    for k in [
                        "cell_id",
                        "arm",
                        "acquisition_seed",
                        "optimizer_seed",
                        "updates",
                        "feedback",
                        "alpha",
                        "M",
                    ]
                }
                | {
                    "metric": metric,
                    "notes": counts[cid],
                    "mean": mean,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
    # Do not pool different feedback budgets, radii, cohorts, or optimizer-only controls.
    grouped = defaultdict(list)
    for c in cells:
        if c["optimizer_seed"] == c["acquisition_seed"]:
            grouped[(c["arm"], c["updates"], c["feedback"], c["alpha"], c["M"])].append(c)
    contrasts = []
    for key, group in grouped.items():
        if len(group) != len(pool_seeds) or {c["acquisition_seed"] for c in group} != pool_seeds:
            continue
        group = sorted(group, key=lambda c: c["acquisition_seed"])
        ids = sorted(prompts[group[0]["cell_id"]])
        if any(sorted(prompts[c["cell_id"]]) != ids for c in group):
            raise ValueError("Pooled source identities differ")
        for metric in METRICS:
            matrix = [[prompts[c["cell_id"]][p][metric] for p in ids] for c in group]
            mean, lo, hi = bootstrap(matrix, bootstrap_seed)
            rows.append(
                {
                    "cell_id": "pooled_" + str(key),
                    "arm": key[0],
                    "acquisition_seed": seed_label,
                    "optimizer_seed": seed_label,
                    "updates": key[1],
                    "feedback": key[2],
                    "alpha": key[3],
                    "M": key[4],
                    "metric": metric,
                    "notes": len({n["id"] for c in group for n in c["notes"]}),
                    "mean": mean,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )

    def contrast(first, second, name):
        ids = sorted(prompts[first["cell_id"]])
        if ids != sorted(prompts[second["cell_id"]]):
            raise ValueError("Paired source identities differ")
        for metric in METRICS:
            values = [
                prompts[first["cell_id"]][p][metric] - prompts[second["cell_id"]][p][metric]
                for p in ids
            ]
            mean, lo, hi = bootstrap([values], bootstrap_seed)
            contrasts.append(
                {
                    "contrast": name,
                    "seed": first["acquisition_seed"],
                    "optimizer_seed": first["optimizer_seed"],
                    "updates": first["updates"],
                    "feedback": first["feedback"],
                    "alpha": first["alpha"],
                    "M": first["M"],
                    "metric": metric,
                    "estimate": mean,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "values": values,
                }
            )

    for c in cells:
        if c["updates"] > 0:
            anchor = [
                b
                for b in cells
                if b["updates"] == 0
                and all(
                    b[k] == c[k]
                    for k in ["arm", "acquisition_seed", "optimizer_seed", "feedback", "alpha", "M"]
                )
            ]
            if len(anchor) == 1:
                contrast(c, anchor[0], c["arm"] + "-minus-T0")
        if c["arm"] == "envelope":
            for arm in ["base", "judge_optimized"]:
                matches = [
                    b
                    for b in cells
                    if b["arm"] == arm
                    and all(
                        b[k] == c[k]
                        for k in ["acquisition_seed", "optimizer_seed", "updates", "feedback"]
                    )
                ]
                if len(matches) == 1:
                    contrast(c, matches[0], "envelope-minus-" + arm)
    by = defaultdict(list)
    for c in contrasts:
        if c["optimizer_seed"] == c["seed"]:
            by[
                (c["contrast"], c["updates"], c["feedback"], c["alpha"], c["M"], c["metric"])
            ].append(c)
    for key, cs in by.items():
        if len(cs) == len(pool_seeds) and {c["seed"] for c in cs} == pool_seeds:
            mean, lo, hi = bootstrap(
                [c["values"] for c in sorted(cs, key=lambda c: c["seed"])], bootstrap_seed
            )
            contrasts.append(
                {
                    "contrast": key[0],
                    "seed": "pooled",
                    "optimizer_seed": seed_label,
                    "updates": key[1],
                    "feedback": key[2],
                    "alpha": key[3],
                    "M": key[4],
                    "metric": key[5],
                    "estimate": mean,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
    output = Path(output)
    write_csv(output / "cells_judge_scores.csv", rows)
    if contrasts:
        write_csv(
            output / "contrasts.csv",
            [{k: v for k, v in c.items() if k != "values"} for c in contrasts],
        )
    atomic_json(output / "per_prompt_judge_scores.json", prompts)
    atomic_json(
        output / "bootstrap.json",
        {
            "seed": bootstrap_seed,
            "replicates": 2000,
            "pool_seeds": sorted(pool_seeds),
            "unit": "encounter means; pooled crossed seed and encounter identities",
            "missing": "No imputation; incomplete declared seed groups not pooled",
        },
    )
    return rows
