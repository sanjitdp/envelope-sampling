import argparse
import itertools
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from envelope_sampling import io, math
from envelope_sampling.io import read_json, stable_seed, write_csv
from envelope_sampling.math import envelope

from . import optim, problems, storage
from .optim import optimize_bonus
from .problems import acquisition, make_problem

IDENTITY = ("regime", "size", "data_seed", "beta", "radius")


def rejection_prefix(env, beta, s, target, cap, seed):
    rng = np.random.default_rng(seed)
    accepted, consumed, generated = [], 0, 0
    while len(accepted) < target and consumed < cap:
        batch = min(8192, cap - consumed)
        draws = rng.choice(len(env.log_q), batch, p=np.exp(env.log_q))
        keep = np.flatnonzero(np.log(rng.random(batch)) <= env.log_weight[draws] - beta * s)
        generated += batch
        need = target - len(accepted)
        if len(keep) >= need:
            consumed += int(keep[need - 1]) + 1
            accepted.extend(draws[keep[:need]].tolist())
        else:
            consumed += batch
            accepted.extend(draws[keep].tolist())
    return np.asarray(accepted, dtype=np.int32), consumed, generated


def run_cell(spec, config, output):
    path = output / "cells" / f"{storage.cell_id(spec)}.npz"
    previous = storage.completed_cell(path)
    if previous:
        return previous
    regime, size, seed, beta, radius = spec
    problem = make_problem(regime, size, seed)
    _, q, _, diag = acquisition(problem, beta, *config["radius_profiles"][radius])
    env = envelope(np.log(q), beta, diag["M"], diag["S"])
    target = np.exp(env.log_rho)
    bad = problem["h"] - problem["j"] < -1e-10
    rare_bad = bad & (q < 1 / size)
    identity = dict(zip(IDENTITY, spec))
    rows, logs = [], []
    for method, rate in config["methods"].items():
        for optimizer_seed in config["optimizer_seeds"]:
            trace = optimize_bonus(
                np.log(q),
                env.log_weight,
                steps=config["steps"],
                method=method,
                learning_rate=rate,
                seed=optimizer_seed,
                init_noise=config["init_noise"],
                batch_size=config["batch_size"],
            )
            for step, record in trace.items():
                log_policy = record["log_policy"]
                policy = np.exp(log_policy)
                kl = max(0.0, float(policy @ (log_policy - env.log_rho)))
                log_coverage = float(np.max(env.log_rho - log_policy))
                rows.append(
                    identity
                    | {
                        "method": method,
                        "optimizer_seed": optimizer_seed,
                        "steps": step,
                        "learning_rate": rate,
                        "M": diag["M"],
                        "S": diag["S"],
                        "tv_to_envelope": float(0.5 * np.abs(policy - target).sum()),
                        "reverse_kl": kl,
                        "objective_gap": kl / beta,
                        "log_coverage_ratio": log_coverage,
                        "coverage_ratio": float(np.exp(log_coverage)),
                        "bad_mass": float(policy[bad].sum()),
                        "rare_bad_mass": float(policy[rare_bad].sum()),
                        "target_bad_mass": float(target[bad].sum()),
                        "target_rare_bad_mass": float(target[rare_bad].sum()),
                        **{
                            k: record[k]
                            for k in (
                                "gradient_norm",
                                "seconds",
                                "state_evaluations",
                                "sampled_training_draws",
                            )
                        },
                    }
                )
                logs.append(log_policy)
    start = time.perf_counter()
    accepted, consumed, generated = rejection_prefix(
        env,
        beta,
        diag["S"],
        config["rejection_outputs"],
        config["rejection_cap"],
        stable_seed("bonus_direct_rejection", *spec),
    )
    rejection = identity | {
        "target_outputs": config["rejection_outputs"],
        "proposal_cap": config["rejection_cap"],
        "accepted_outputs": len(accepted),
        "logical_proposals": consumed,
        "generated_proposals": generated,
        "acceptance_uniforms": generated,
        "target_reached": len(accepted) == config["rejection_outputs"],
        "seconds": time.perf_counter() - start,
        "expected_proposals_per_output": float(np.exp(-env.log_acceptance)),
    }
    metadata = {"spec": spec, "optimization": rows, "rejection": rejection}
    storage.save_cell(
        path,
        {
            "log_q": env.log_q,
            "log_weight": env.log_weight,
            "log_target": env.log_rho,
            "trace_log_policies": np.asarray(logs),
            "p": problem["p"],
            "h": problem["h"],
            "j": problem["j"],
            "rejection_accepted": accepted,
        },
        metadata,
    )
    return metadata


def specs(config):
    return list(
        itertools.product(
            *(config[k] for k in ("regimes", "sizes", "data_seeds", "betas", "radius_profiles"))
        )
    )


def summarize(config, output, design):
    rows, rejection = [], []
    count = 0
    for spec in design:
        meta = storage.completed_cell(output / "cells" / f"{storage.cell_id(spec)}.npz")
        if meta:
            count += 1
            rows.extend(meta["optimization"])
            rejection.append(meta["rejection"])
    table = []
    for method, beta in itertools.product(config["methods"], [*config["betas"], "all"]):
        fits = [
            r
            for r in rows
            if r["method"] == method
            and r["steps"] == max(config["steps"])
            and (beta == "all" or r["beta"] == beta)
        ]
        table.append(
            {
                "method": method,
                "beta": beta,
                "fits": len(fits),
                "tv_below_0p01": sum(r["tv_to_envelope"] < 0.01 for r in fits),
                "coverage_below_1p1": sum(r["coverage_ratio"] < 1.1 for r in fits),
                "mean_tv": float(np.mean([r["tv_to_envelope"] for r in fits])) if fits else None,
                "max_tv": max((r["tv_to_envelope"] for r in fits), default=None),
            }
        )
    if rows:
        write_csv(output / "optimization.csv", rows)
        write_csv(output / "rejection.csv", rejection)
        write_csv(output / "bonus_convergence.csv", table)
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Optimize the frozen envelope bonus and compare rejection sampling."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-cells", type=int)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.workers < 1 or (args.max_cells is not None and args.max_cells < 1):
        parser.error("Workers and maximum cells must be positive")
    for key in ("rejection_outputs", "rejection_cap"):
        if config[key] < 1:
            raise ValueError(key)
    design = specs(config)
    if len(design) != len(set(design)):
        raise ValueError("Duplicate grid settings")
    import sys

    modules = [sys.modules[__name__], optim, problems, storage, io, math]
    with storage.run_directory(args.output, config, modules) as output:
        if not args.summarize_only:
            pending = [
                spec
                for spec in design
                if not storage.completed_cell(output / "cells" / f"{storage.cell_id(spec)}.npz")
            ]
            if args.max_cells is not None:
                pending = pending[: args.max_cells]
            if args.workers == 1:
                for spec in pending:
                    run_cell(spec, config, output)
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    for _ in pool.map(
                        run_cell, pending, itertools.repeat(config), itertools.repeat(output)
                    ):
                        pass
        count = summarize(config, output, design)
        names = ["manifest.json"] + (
            ["optimization.csv", "rejection.csv", "bonus_convergence.csv"] if count else []
        )
        storage.finish(output, count, len(design), names)
        print(f"Completed {count}/{len(design)} settings; results: {output}")


if __name__ == "__main__":
    main()
