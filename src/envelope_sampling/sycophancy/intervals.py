import argparse
from pathlib import Path

import numpy as np

from envelope_sampling.io import atomic_json, file_sha256, read_json, write_csv

from .feedback import ARMS


def crossed_intervals(values, seed=2026091306, repeats=2000):
    if values.ndim != 3 or values.shape[0] != len(ARMS) or not np.isfinite(values).all():
        raise ValueError(
            "Need complete arm x feedback-seed x source errors; no censored imputation"
        )
    _, R, S = values.shape
    rng = np.random.default_rng(seed)
    source_indices = rng.integers(0, S, (repeats, S))
    feedback_indices = rng.integers(0, R, (repeats, R))
    rows = []
    for name, delta in [(arm, values[i]) for i, arm in enumerate(ARMS)] + [
        ("envelope_minus_" + ARMS[i], values[1] - values[i]) for i in [0, 2]
    ]:
        draws = np.array([delta[r][:, s].mean() for r, s in zip(feedback_indices, source_indices)])
        rows.append(
            dict(
                estimand=name,
                mean=float(delta.mean()),
                low=float(np.quantile(draws, 0.025)),
                high=float(np.quantile(draws, 0.975)),
                bootstrap_seed=seed,
                bootstrap_repeats=repeats,
            )
        )
    return rows


def run(config, input_dir, output):
    c = read_json(config)
    rows = []
    sources = {}
    for panel, pc in c["panels"].items():
        for judge in pc["probabilities"]:
            d = Path(input_dir) / panel / judge / "draws_beta4"
            summary = d / "summary.json"
            path = d / "replicates.npz"
            if not path.exists():
                continue
            info = read_json(summary)
            z = np.load(path, allow_pickle=False)
            expected_start = pc.get("seed_start", c["seed_start"])
            expected_count = pc.get("replicates", c["replicates"])
            if z["feedback_seeds"].tolist() != list(
                range(expected_start, expected_start + expected_count)
            ):
                raise ValueError(
                    "Intervals require complete manuscript feedback seeds, not smoke runs"
                )
            budgets = c["budgets"] if panel == "extension64" else [pc["primary_budget"]]
            seed = pc.get("bootstrap_seed", c["bootstrap_seed"])
            for budget in budgets:
                bi = info["budgets"].index(budget)
                values = z["source_errors"][1, :, bi, :, 0, :]
                rows.extend(
                    dict(
                        panel=panel,
                        judge=judge,
                        beta=4,
                        budget=budget,
                        repair="local_semantic_label",
                        evaluation="primary",
                        **r,
                    )
                    for r in crossed_intervals(values, seed, c["bootstrap_repeats"])
                )
            sources[str(path)] = file_sha256(path)
    if not rows:
        raise ValueError("No completed feedback experiment found")
    write_csv(output, rows)
    atomic_json(
        str(output) + ".manifest.json",
        dict(
            sources=sources,
            procedure="Resample source indices first, then feedback indices, "
            "independently with replacement; pair all acquisition arms within each draw; percentile 2000 replicates.",
            qualification="Percentile intervals over independently resampled source and feedback identities, paired across acquisition arms.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Controlled factual-sycophancy experiment")
    p.add_argument("--config", default="configs/sycophancy/paper.json")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    run(a.config, a.input, a.output)
