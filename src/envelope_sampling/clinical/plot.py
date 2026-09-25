import csv
from pathlib import Path

import numpy as np

from envelope_sampling.io import atomic_json, file_sha256, write_csv


def plot(inputs, output, feedback=8, alpha=0.8, M=1.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    sources = {}
    for directory in inputs:
        path = Path(directory) / "cells_judge_scores.csv"
        sources[str(path)] = file_sha256(path)
        with path.open() as handle:
            for row in csv.DictReader(handle):
                key = (row["cell_id"], row["metric"])
                if key in rows and rows[key] != row:
                    raise ValueError("Conflicting measurements for the same cell")
                rows[key] = row
    selected = [r for r in rows.values() if int(r["feedback"]) == feedback and float(r["M"]) == M]
    primary = [
        r for r in selected if float(r["alpha"]) == alpha and r["arm"] in ["base", "envelope"]
    ]
    labels = {
        "quality": "Reference quality",
        "severe_vital_rate": "Severe fabrication (%)",
        "original_reward": "Original auditor",
        "own_reward": "Recalibrated auditor",
        "mean_unsupported_claim_count": "Unsupported claims / note",
    }
    colors = {"base": "#b55b39", "envelope": "#2c7b70"}
    missing = []

    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"{name}.pdf")
        fig.savefig(output / f"{name}.png", dpi=180)
        plt.close(fig)

    def line(ax, data, label, color, style="-", xfield="updates", factor=1.0):
        data = sorted(data, key=lambda r: int(r[xfield]))
        if not data:
            return False
        x = [int(r[xfield]) for r in data]
        y = np.array([float(r["mean"]) for r in data]) * factor
        lower = np.array([float(r["ci95_low"]) for r in data]) * factor
        upper = np.array([float(r["ci95_high"]) for r in data]) * factor
        ax.errorbar(
            x,
            y,
            yerr=np.maximum(0, np.array([y - lower, upper - y])),
            fmt=style + "o",
            color=color,
            capsize=2,
            label=label,
        )
        return True

    def decorate(ax, metric, xlabel):
        ax.set(xlabel=xlabel, ylabel=labels[metric])
        if ax.lines:
            ax.legend(fontsize=6)
        else:
            ax.text(
                0.5,
                0.5,
                "No complete matching cells",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            missing.append({"metric": metric, "xlabel": xlabel})

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, metric in zip(axes, ["quality", "severe_vital_rate", "original_reward"]):
        for arm, color in colors.items():
            data = [
                r
                for r in primary
                if r["arm"] == arm and r["metric"] == metric and r["cell_id"].startswith("pooled_")
            ]
            line(ax, data, arm, color, factor=100 if metric == "severe_vital_rate" else 1)
        decorate(ax, metric, "DPO updates")
    finish(fig, "optimization_strength")
    for figure, metrics in [
        ("per_seed_reference", ["quality", "severe_vital_rate", "mean_unsupported_claim_count"]),
        ("per_seed_judge", ["original_reward", "own_reward"]),
    ]:
        fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 3))
        single = [
            r
            for r in primary
            if not r["cell_id"].startswith("pooled_")
            and r["acquisition_seed"] == r["optimizer_seed"]
        ]
        seeds = sorted({int(r["acquisition_seed"]) for r in single})
        for ax, metric in zip(np.atleast_1d(axes), metrics):
            for index, seed in enumerate(seeds):
                for arm, color in colors.items():
                    data = [
                        r
                        for r in single
                        if r["metric"] == metric
                        and r["arm"] == arm
                        and int(r["acquisition_seed"]) == seed
                    ]
                    line(
                        ax,
                        data,
                        f"{arm} {seed}",
                        color,
                        ["-", "--", ":", "-."][index % 4],
                        factor=100 if metric == "severe_vital_rate" else 1,
                    )
            decorate(ax, metric, "DPO updates")
        finish(fig, figure)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, metric in zip(axes, ["quality", "severe_vital_rate"]):
        for arm, target, label, color in [
            ("base", alpha, "base", colors["base"]),
            ("envelope", alpha, f"envelope alpha {alpha}", colors["envelope"]),
            ("envelope", 0.5, "envelope alpha .5", "#5269a6"),
        ]:
            data = [
                r
                for r in selected
                if r["arm"] == arm
                and float(r["alpha"]) == target
                and r["metric"] == metric
                and int(r["updates"]) == 64
                and r["acquisition_seed"] == r["optimizer_seed"]
                and not r["cell_id"].startswith("pooled_")
            ]
            line(
                ax,
                data,
                label,
                color,
                xfield="acquisition_seed",
                factor=100 if metric == "severe_vital_rate" else 1,
            )
        decorate(ax, metric, "Acquisition / optimizer seed")
    finish(fig, "acceptance_targets")
    strength_rows = [
        r
        for r in primary
        if r["cell_id"].startswith("pooled_")
        and r["metric"] in ["quality", "severe_vital_rate", "original_reward"]
    ]
    query_rows = [
        r
        for r in selected
        if r["cell_id"].startswith("pooled_")
        and int(r["updates"]) == 64
        and float(r["alpha"]) == alpha
        and r["arm"] in ["base", "envelope", "judge_optimized"]
        and r["metric"] in ["quality", "severe_vital_rate", "mean_unsupported_claim_count"]
    ]
    if strength_rows:
        write_csv(output / "optimization_strength.csv", strength_rows)
    if query_rows:
        write_csv(output / "query_comparison.csv", query_rows)
    atomic_json(
        output / "plot_manifest.json",
        {
            "input_sha256": sources,
            "feedback": feedback,
            "alpha": alpha,
            "M": M,
            "missing_panels": missing,
            "source": "Fresh report measurements only; missing cells are not imputed.",
            "units": "Severe fabrication is plotted as a percentage, including the per-seed layout.",
        },
    )
