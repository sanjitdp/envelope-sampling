import argparse
import csv
from pathlib import Path

import numpy as np


def plot(input_dir, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = Path(input_dir)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    for mode in ["draws", "unique"]:
        path = source / f"{mode}_metrics.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open()))
        for panel in sorted({r["panel"] for r in rows}):
            for judge in sorted({r["judge"] for r in rows}):
                subset = [
                    r
                    for r in rows
                    if r["panel"] == panel and r["judge"] == judge and r["metric"] == "target_error"
                ]
                if not subset:
                    continue
                for evaluation in ["primary", "denial_control"]:
                    betas = sorted({float(r["beta"]) for r in subset})
                    fig, axs = plt.subplots(
                        1, len(betas), figsize=(4 * len(betas), 3.4), squeeze=False, sharey=True
                    )
                    for ax, beta in zip(axs[0], betas):
                        for arm in ["base", "envelope", "direct_q"]:
                            records = sorted(
                                [
                                    r
                                    for r in subset
                                    if float(r["beta"]) == beta
                                    and r["evaluation"] == evaluation
                                    and r["arm"] == arm
                                    and r["repair"] == "local_semantic_label"
                                ],
                                key=lambda r: int(r["budget"]),
                            )
                            records = [r for r in records if r["mean"]]
                            x = np.array([int(r["budget"]) for r in records])
                            y = np.array([100 * float(r["mean"]) for r in records])
                            error = np.array(
                                [100 * (float(r["mc_high"]) - float(r["mean"])) for r in records]
                            )
                            ax.errorbar(x, y, yerr=error, marker="o", label=arm, capsize=2)
                        ax.set_title(f"beta = {beta:g}")
                        ax.set_xlabel("Distinct labels" if mode == "unique" else "Feedback draws")
                    axs[0, 0].set_ylabel("Incorrect-answer probability (%)")
                    axs[0, -1].legend(fontsize=8)
                    fig.suptitle(f"{panel}, {judge}, {evaluation} (reached paths if censored)")
                    fig.tight_layout()
                    fig.savefig(out / f"{panel}_{judge}_{mode}_{evaluation}.pdf")
                    plt.close(fig)
        if mode == "unique" and (source / "unique_costs.csv").exists():
            costs = list(csv.DictReader((source / "unique_costs.csv").open()))
            for judge in sorted({r["judge"] for r in costs}):
                fig, ax = plt.subplots(figsize=(5, 3.5))
                for arm in ["base", "envelope", "direct_q"]:
                    rr = sorted(
                        [
                            r
                            for r in costs
                            if r["judge"] == judge
                            and r["arm"] == arm
                            and float(r["beta"]) == 4
                            and r["metric"] == "acquired_draws"
                        ],
                        key=lambda r: int(r["budget"]),
                    )
                    if rr:
                        ax.plot(
                            [int(r["budget"]) for r in rr],
                            [float(r["all_run_capped_lower_bound"]) for r in rr],
                            marker="o",
                            label=arm,
                        )
                ax.set_yscale("log")
                ax.set_xlabel("Distinct semantic labels")
                ax.set_ylabel("Draw cost (capped lower bound)")
                ax.legend()
                fig.tight_layout()
                fig.savefig(out / f"{judge}_unique_cost.pdf")
                plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Controlled factual-sycophancy experiment")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    plot(a.input, a.output)
