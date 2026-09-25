import argparse
import itertools
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from envelope_sampling import io, math
from envelope_sampling.io import read_json, write_csv

from . import problems, simulation, storage
from .problems import ARMS
from .simulation import METRICS, run_cell

IDENTITY = ("regime", "size", "data_seed", "beta", "radius", "repair")


def validate(config):
    for key in ("regimes", "sizes", "data_seeds", "betas", "radius_profiles", "budgets"):
        if not config.get(key) or len(config[key]) != len(set(config[key])):
            raise ValueError(f"Expected nonempty unique values: {key}")
    if not set(config["regimes"]) <= {"rare_equal", "rare_heterogeneous"}:
        raise ValueError("The paper feedback experiment uses the two rare-mode regimes")
    if min(config["sizes"]) < 5 or min(config["betas"]) <= 0 or min(config["budgets"]) < 0:
        raise ValueError("Invalid support, beta, or label budget")
    if config["feedback_repeats"] < 2:
        raise ValueError("At least two feedback repetitions required")
    if any(len(v) != 2 or min(v) < 1 for v in config["radius_profiles"].values()):
        raise ValueError("Radius profiles must be pairs of multipliers >= 1")


def specs(config):
    return [
        spec + ("state",)
        for spec in itertools.product(
            *(config[k] for k in ("regimes", "sizes", "data_seeds", "betas", "radius_profiles"))
        )
    ]


def interval(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, None, None, None
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    half = float(t.ppf(0.975, len(values) - 1)) * se
    return mean, se, mean - half, mean + half


def summarize(config, output):
    rows, paired, costs = [], defaultdict(dict), []
    count = 0
    for spec in specs(config):
        path = output / "cells" / f"{storage.cell_id(spec)}.npz"
        meta = storage.completed_cell(path)
        if meta is None:
            continue
        count += 1
        diag = meta["diagnostics"]
        with np.load(path) as saved:
            metrics = saved["metrics"]
        identity = dict(zip(IDENTITY, spec))
        for ai, arm in enumerate(ARMS):
            for bi, budget in enumerate(config["budgets"]):
                row = identity | {"arm": arm, "budget": budget}
                for mi, metric in enumerate(METRICS):
                    row[metric + "_mean"] = float(metrics[ai, :, bi, mi].mean())
                    row[metric + "_sd"] = float(metrics[ai, :, bi, mi].std(ddof=1))
                row |= {"coverage": diag["coverage_by_arm"][arm]}
                row |= {
                    k: diag[k]
                    for k in ("M", "S", "envelope_tv_from_q", "rejection_proposals_per_label")
                }
                rows.append(row)
                costs.append(
                    identity
                    | {
                        "arm": arm,
                        "budget": budget,
                        "categorical_draws_per_path": budget,
                        "enumerated_states": spec[1],
                        "expected_rejection_proposals_per_path": budget
                        * diag["rejection_proposals_per_label"]
                        if arm == "envelope"
                        else None,
                    }
                )
                if arm != "envelope":
                    key = spec[:2] + spec[3:] + (arm, budget)
                    paired[key][spec[2]] = float(
                        (metrics[-1, :, bi, 0] - metrics[ai, :, bi, 0]).mean()
                    )
    contrasts = []
    fields = ("regime", "size", "beta", "radius", "repair", "comparator", "budget")
    for key, values in paired.items():
        mean, se, low, high = interval(list(values.values()))
        contrasts.append(
            dict(zip(fields, key))
            | {
                "data_seeds": len(values),
                "expected_data_seeds": len(config["data_seeds"]),
                "complete_seed_panel": set(values) == set(config["data_seeds"]),
                "envelope_minus_comparator_regret": mean,
                "seed_cluster_se": se,
                "ci95_low": low,
                "ci95_high": high,
            }
        )
    if rows:
        write_csv(output / "all_cells.csv", rows)
        write_csv(output / "paired_comparisons.csv", contrasts)
        write_csv(output / "costs.csv", costs)
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Run paired finite-state recalibration simulations."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cells", type=int)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    validate(config)
    if args.max_cells is not None and args.max_cells < 1:
        parser.error("--max-cells must be positive")
    import sys

    modules = [sys.modules[__name__], problems, simulation, storage, io, math]
    with storage.run_directory(args.output, config, modules) as output:
        executed = 0
        if not args.summarize_only:
            for spec in specs(config):
                path = output / "cells" / f"{storage.cell_id(spec)}.npz"
                if storage.completed_cell(path):
                    continue
                if args.max_cells is not None and executed >= args.max_cells:
                    break
                start = time.perf_counter()
                metrics, diagnostics = run_cell(spec, config)
                storage.save_cell(
                    path,
                    {"metrics": metrics},
                    {
                        "spec": spec,
                        "diagnostics": diagnostics,
                        "seconds": time.perf_counter() - start,
                        "arms": ARMS,
                        "metrics": METRICS,
                        "axes": ["arm", "feedback_repeat", "budget", "metric"],
                    },
                )
                executed += 1
        count = summarize(config, output)
        names = ["manifest.json"] + (
            ["all_cells.csv", "paired_comparisons.csv", "costs.csv"] if count else []
        )
        storage.finish(output, count, len(specs(config)), names)
        print(f"Completed {count}/{len(specs(config))} cells; results: {output}")


if __name__ == "__main__":
    main()
