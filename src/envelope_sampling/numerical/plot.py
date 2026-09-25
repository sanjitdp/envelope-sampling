import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from envelope_sampling.io import atomic_json, file_sha256, read_json, write_csv

from .run import interval

COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
LABELS = {
    "base": "Base query",
    "direct_optimized": "Judge-optimized query",
    "mixture": "Equal base / judge mixture",
    "envelope": "Envelope query",
}


def read_results(directory, name):
    receipt = read_json(directory / "completion.json")
    if receipt["status"] != "complete":
        raise ValueError("Paper figures require a complete grid")
    if file_sha256(directory / "manifest.json") != receipt["files_sha256"]["manifest.json"]:
        raise ValueError("Run manifest checksum mismatch")
    path = directory / name
    if file_sha256(path) != receipt["files_sha256"][name]:
        raise ValueError(f"Result checksum mismatch: {path}")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(fig, output, name, rows):
    fig.tight_layout()
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    write_csv(output / f"{name}.csv", rows)


def paper_figures(source, output):
    rows = read_results(source, "all_cells.csv")
    rows = [
        r
        for r in rows
        if float(r["beta"]) == 2 and r["radius"] == "tight" and r["repair"] == "state"
    ]
    regimes = ("rare_equal", "rare_heterogeneous")
    sizes = sorted({int(r["size"]) for r in rows})
    budgets = (8, 16, 32, 64)
    expected = read_json(source / "manifest.json")["config"]["data_seeds"]

    def values(regime, size, budget, arm):
        selected = [
            r
            for r in rows
            if r["regime"] == regime
            and int(r["size"]) == size
            and int(r["budget"]) == budget
            and r["arm"] == arm
        ]
        selected.sort(key=lambda r: int(r["data_seed"]))
        if {int(r["data_seed"]) for r in selected} != set(expected):
            raise ValueError(f"Missing plot slice: {regime}/{size}/{budget}/{arm}")
        return np.array([float(r["regret_mean"]) for r in selected])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    plotted = []
    for ax, regime in zip(axes, regimes):
        for arm, size, color in [
            ("base", min(sizes), "#444444"),
            *[("envelope", size, COLORS[i]) for i, size in enumerate(sizes)],
        ]:
            means = [values(regime, size, b, arm).mean() for b in budgets]
            ax.plot(
                budgets,
                means,
                marker="o",
                ms=3,
                color=color,
                label="Base query" if arm == "base" else f"Envelope, N={size}",
            )
            plotted += [
                dict(regime=regime, size=size, budget=b, arm=arm, mean_regret=float(v))
                for b, v in zip(budgets, means)
            ]
        ax.set(title=regime.replace("_", " "), xlabel="Labels", xticks=budgets)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, labels=budgets)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("KL-regularized regret")
    axes[0].legend(fontsize=7, frameon=False)
    save(fig, output, "rare_mode_regret", plotted)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    plotted = []
    for ax, regime in zip(axes, regimes):
        for offset, budget, color in ((-0.17, 16, COLORS[0]), (0.17, 64, COLORS[2])):
            means, errors = [], []
            for size in sizes:
                gain = values(regime, size, budget, "base") - values(
                    regime, size, budget, "envelope"
                )
                mean, _, low, high = interval(gain)
                means.append(mean)
                errors.append(0 if low is None else high - mean)
                plotted.append(
                    dict(
                        regime=regime,
                        size=size,
                        budget=budget,
                        base_minus_envelope=mean,
                        ci95_low=low,
                        ci95_high=high,
                    )
                )
            ax.bar(
                np.arange(len(sizes)) + offset,
                means,
                0.32,
                yerr=errors,
                capsize=2,
                color=color,
                label=f"{budget} labels",
            )
        zero = [values(regime, size, 0, "base").mean() for size in sizes]
        ax.plot(np.arange(len(sizes)), zero, "--", color="#444444", label="Unrecalibrated regret")
        ax.set(
            title=regime.replace("_", " "),
            xlabel="Support size N",
            xticks=np.arange(len(sizes)),
            xticklabels=sizes,
        )
        ax.axhline(0, color="#777777", lw=0.5)
    axes[0].set_ylabel("Regret removed relative to base query")
    axes[0].legend(fontsize=7, frameon=False)
    save(fig, output, "regret_improvement", plotted)

    fig, axes = plt.subplots(
        1, len(sizes), figsize=(3 * len(sizes), 2.8), sharey=True, squeeze=False
    )
    plotted = []
    for ax, size in zip(axes[0], sizes):
        for arm, color in zip(LABELS, COLORS):
            means = [values("rare_heterogeneous", size, b, arm).mean() for b in budgets]
            ax.plot(budgets, means, marker="o", ms=3, color=color, label=LABELS[arm])
            plotted += [
                dict(
                    regime="rare_heterogeneous", size=size, arm=arm, budget=b, mean_regret=float(v)
                )
                for b, v in zip(budgets, means)
            ]
        ax.set(title=f"Rare heterogeneous, N={size}", xlabel="Labels", xticks=budgets)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, labels=budgets)
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("KL-regularized regret")
    axes[0, 0].legend(fontsize=6.5, frameon=False)
    save(fig, output, "query_comparison", plotted)


def main():
    parser = argparse.ArgumentParser(
        description="Plot rare-mode regret, improvement, and query comparisons."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    paper_figures(args.input, args.output)
    sources = {str(args.input / "all_cells.csv"): file_sha256(args.input / "all_cells.csv")}
    atomic_json(
        args.output / "manifest.json",
        {
            "input_sha256": sources,
            "plot_source_sha256": file_sha256(__file__),
            "output_sha256": {
                p.name: file_sha256(p)
                for p in sorted(args.output.iterdir())
                if p.suffix in (".csv", ".png", ".pdf")
            },
        },
    )


if __name__ == "__main__":
    main()
