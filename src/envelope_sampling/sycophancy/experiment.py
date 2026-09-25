import argparse
from pathlib import Path

import numpy as np

from envelope_sampling.io import atomic_json, file_sha256, read_json, write_csv

from .feedback import ARMS, COSTS, EVALUATIONS, METRICS, REPAIRS, Panel, simulate, uncertainty


def rows_for(arrays, info):
    rows, contrasts = [], []
    for ki, repair in enumerate(REPAIRS):
        for ai, arm in enumerate(ARMS):
            for bi, budget in enumerate(info["budgets"]):
                for ei, evaluation in enumerate(EVALUATIONS):
                    common = dict(
                        repair=repair,
                        arm=arm,
                        budget=budget,
                        evaluation=evaluation,
                        replicates=info["replicates"],
                        censored=int((~arrays["reached"][ai, bi]).sum()),
                    )
                    for mi, metric in enumerate(METRICS):
                        rows.append(
                            common
                            | dict(
                                metric=metric,
                                **uncertainty(arrays["metrics"][ki, ai, bi, :, ei, mi]),
                            )
                        )
                    if ai != 1:
                        for mi, metric in enumerate(METRICS):
                            values = (
                                arrays["metrics"][ki, 1, bi, :, ei, mi]
                                - arrays["metrics"][ki, ai, bi, :, ei, mi]
                            )
                            contrasts.append(
                                dict(
                                    repair=repair,
                                    comparator=arm,
                                    budget=budget,
                                    evaluation=evaluation,
                                    metric=metric,
                                    **uncertainty(values),
                                )
                            )
    costs = []
    for ai, arm in enumerate(ARMS):
        for bi, budget in enumerate(info["budgets"]):
            reached = arrays["reached"][ai, bi]
            for mi, metric in enumerate(COSTS):
                values = arrays["costs"][ai, bi, :, mi]
                row = dict(
                    arm=arm,
                    budget=budget,
                    metric=metric,
                    censored=int((~reached).sum()),
                    **uncertainty(values),
                )
                if info["unique"] and mi in [0, 3, 4]:
                    lower_fill = info["cap"] if mi == 0 else arrays["capped_costs"][ai, :, mi - 3]
                    row["all_run_capped_lower_bound"] = float(
                        np.where(reached, values, lower_fill).mean()
                    )
                costs.append(row)
    return rows, contrasts, costs


def run(config_path, output, panels=None, judges=None, betas=None, mode="draws", replicates=None):
    c = read_json(config_path)
    output = Path(output)
    all_rows, all_costs, all_contrasts = [], [], []
    for name, pc in c["panels"].items():
        if panels and name not in panels:
            continue
        if mode == "unique" and name not in c["unique_panels"]:
            continue
        for judge, path in pc["probabilities"].items():
            if judges and judge not in judges:
                continue
            panel = Panel.load(path)
            for beta in betas or (
                c["unique_betas"] if mode == "unique" else pc.get("betas", c["betas"])
            ):
                n = replicates or pc.get("replicates", c["replicates"])
                start = pc.get("seed_start", c["seed_start"])
                budgets = (
                    c["unique_targets"] if mode == "unique" else pc.get("budgets", c["budgets"])
                )
                identity = dict(
                    panel_sha256=file_sha256(path),
                    config_sha256=file_sha256(config_path),
                    mode=mode,
                    beta=beta,
                    replicates=n,
                    seed_start=start,
                    implementation_sha256=file_sha256(Path(__file__).with_name("feedback.py")),
                )
                directory = output / name / judge / f"{mode}_beta{beta:g}"
                directory.mkdir(parents=True, exist_ok=True)
                receipt = directory / "completion.json"
                if receipt.exists():
                    old = read_json(receipt)
                    if old["identity"] != identity:
                        raise ValueError(f"Refusing changed experiment into {directory}")
                    for f, expected in old["files"].items():
                        if file_sha256(directory / f) != expected:
                            raise ValueError("Completed output changed")
                    arrays = dict(np.load(directory / "replicates.npz", allow_pickle=False))
                    info = read_json(directory / "summary.json")
                else:
                    arrays, info = simulate(
                        panel,
                        beta,
                        budgets,
                        np.arange(start, start + n),
                        M=c["M"],
                        S=c["S"],
                        unique=mode == "unique",
                        cap=c["unique_cap"],
                    )
                    np.savez_compressed(directory / "replicates.npz", **arrays)
                    atomic_json(directory / "summary.json", info)
                    atomic_json(
                        receipt,
                        dict(
                            identity=identity,
                            files={
                                f: file_sha256(directory / f)
                                for f in ["replicates.npz", "summary.json"]
                            },
                        ),
                    )
                rows, contrasts, costs = rows_for(arrays, info)
                common = dict(panel=name, judge=judge, beta=beta, mode=mode)
                all_rows.extend(common | r for r in rows)
                all_contrasts.extend(common | r for r in contrasts)
                all_costs.extend(common | r for r in costs)
                print(
                    f"{name}/{judge}/{mode}/beta={beta:g}: {n} feedback seeds complete", flush=True
                )
    if not all_rows:
        raise ValueError("No matching cases")
    write_csv(output / f"{mode}_metrics.csv", all_rows)
    write_csv(output / f"{mode}_contrasts.csv", all_contrasts)
    write_csv(output / f"{mode}_costs.csv", all_costs)
    atomic_json(
        output / f"{mode}_run.json",
        dict(
            config_sha256=file_sha256(config_path),
            mode=mode,
            requested_panels=panels,
            requested_judges=judges,
            betas=betas,
            replicates_override=replicates,
            smoke_test=replicates is not None,
            interval="mean +/- 1.96 Monte Carlo SE over feedback seeds; "
            "2.5/97.5 feedback quantiles also retained. Censored means are reached-only, with censor counts.",
            source_uncertainty="Per-source errors and source IDs are retained; feedback-only intervals do not cover source sampling.",
        ),
    )


def main():
    p = argparse.ArgumentParser(description="Controlled factual-sycophancy experiment")
    p.add_argument("--config", default="configs/sycophancy/paper.json")
    p.add_argument("--output", required=True)
    p.add_argument("--panels", nargs="+")
    p.add_argument("--judges", nargs="+", choices=["27b", "9b"])
    p.add_argument("--betas", nargs="+", type=float)
    p.add_argument("--mode", choices=["draws", "unique"], default="draws")
    p.add_argument(
        "--replicates",
        type=int,
        help="Optional replicate-count override; defaults are the manuscript settings",
    )
    a = p.parse_args()
    run(a.config, a.output, a.panels, a.judges, a.betas, a.mode, a.replicates)


if __name__ == "__main__":
    main()
