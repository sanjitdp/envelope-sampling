import argparse
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from envelope_sampling.io import atomic_json, file_sha256, read_json, write_csv
from envelope_sampling.math import envelope

from .feedback import Panel, log_gibbs

STEPS = (0, 32, 128, 512, 2048)


def optimize_binary(
    log_q,
    log_weight,
    method,
    seed,
    checkpoints=STEPS,
    batch_size=256,
    learning_rate=None,
    adam_moments=(0.9, 0.999),
    epsilon=1e-8,
):
    """Independent binary contexts, vectorized, the same frozen-bonus objective.

    We minimize KL(mu||q)-E_mu[log w]. Multiplying the stated objective
    by beta leaves its optimizer unchanged and fixes the step-size convention.
    For sampled Adam, binomial counts are sufficient statistics of B iid
    on-policy actions; leave-one-out score-function centering is unbiased.
    """
    learning_rate = (
        learning_rate
        if learning_rate is not None
        else (0.1 if method == "natural_gradient" else 0.05)
    )
    b1, b2 = adam_moments
    if learning_rate <= 0 or batch_size < 2 or not (0 <= b1 < 1 and 0 <= b2 < 1) or epsilon <= 0:
        raise ValueError("Invalid optimizer parameters")
    z = np.asarray(log_q).copy()
    assert z.ndim == 2 and z.shape[1] == 2
    rng = np.random.default_rng(seed)
    first = np.zeros_like(z)
    second = np.zeros_like(z)
    result = {}
    started = time.monotonic()
    for step in range(max(checkpoints) + 1):
        lp = z - logsumexp(z, axis=1, keepdims=True)
        p = np.exp(lp)
        residual = lp - log_q - log_weight
        average = np.sum(p * residual, axis=1, keepdims=True)
        gradient = p * (residual - average)
        if step in checkpoints:
            result[step] = {
                "log_policy": lp.copy(),
                "loss": average[:, 0].copy(),
                "gradient_norm": np.linalg.norm(gradient, axis=1),
                "seconds": time.monotonic() - started,
            }
        if step == max(checkpoints):
            break
        if method == "natural_gradient":
            # Fisher geometry removes the rare-state probability factor.
            z -= learning_rate * (residual - average)
        else:
            if method == "sampled_adam":
                n0 = rng.binomial(batch_size, p[:, 0])
                g0 = n0 * (batch_size - n0) / (batch_size * (batch_size - 1))
                g0 *= residual[:, 0] - residual[:, 1]
                gradient = np.column_stack((g0, -g0))
            elif method != "adam":
                raise ValueError(method)
            first = b1 * first + (1 - b1) * gradient
            second = b2 * second + (1 - b2) * gradient * gradient
            t = step + 1
            z -= learning_rate * (first / (1 - b1**t)) / (np.sqrt(second / (1 - b2**t)) + epsilon)
        z -= z.mean(axis=1, keepdims=True)
    return result


def repair_structure(panel, beta):
    """Reward of each of four acquired-label states, plus event masks."""
    p, j, e, s = (panel[k] for k in ("base", "proxy", "error", "semantic_ids"))
    ix = panel["primary"]
    errors = []
    for mask in range(4):
        fitted = j.copy()
        for a in (0, 1):
            if mask & (1 << a):
                fitted[:, a] = -e[:, a]
        errors.append(np.sum(np.exp(log_gibbs(p, fitted, beta)) * e, axis=1))
    event_masks = {}
    for kind in ("local_semantic_label", "local_context_action"):
        masks = np.zeros((len(p), 2, 2, len(p), 2), dtype=bool)
        # Explicit mappings retain source/answer identity across answer orders.
        for ci in range(len(p)):
            if kind == "local_semantic_label":
                relevant = ix[np.any(np.isin(s[ix], s[ci]), axis=1)]
                assert len(relevant) == 2
                for ai in (0, 1):
                    for slot, ri in enumerate(relevant):
                        masks[ci, ai, slot, ri] = s[ri] == s[ci, ai]
            elif ci in ix:
                for ai in (0, 1):
                    masks[ci, ai, 0, ci, ai] = True
        event_masks[kind] = masks
    return np.asarray(errors).T, event_masks


def absence(x, n_contexts, budget):
    """Exact absence probability under balanced random context permutations."""
    q, r = divmod(budget, n_contexts)
    x = np.asarray(x, dtype=np.longdouble)
    part = 1 - np.longdouble(r) / n_contexts * x.sum(axis=-1)
    if n_contexts > 1:
        part += np.longdouble(r * (r - 1)) / (n_contexts * (n_contexts - 1)) * x.prod(axis=-1)
    return np.asarray(np.prod(1 - x, axis=-1) ** q * part, dtype=float)


def repair_expectations(law, panel, optimized_errors, masks, budget):
    # np.einsum uses full measured laws only in this evaluator, never optimization.
    events = np.einsum("caskb,kb->cas", masks, law, optimize=True)
    n = len(panel["primary"])
    a0 = absence(events[:, 0], n, budget)
    a1 = absence(events[:, 1], n, budget)
    neither = absence(events[:, 0] + events[:, 1], n, budget)
    probs = np.column_stack((neither, a1 - neither, a0 - neither, 1 - a0 - a1 + neither))
    if probs.min() < -1e-11 or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Invalid exact repair-state probabilities")
    probs = np.maximum(probs, 0)
    probs /= probs.sum(axis=1, keepdims=True)
    return np.sum(probs * optimized_errors, axis=1), probs[:, 3]


def run(config, output, panels=None, betas=None):
    c = read_json(config)
    parameters = c["bonus"]
    steps, methods = parameters["checkpoints"], parameters["methods"]
    batch_size = parameters["sampled_batch_size"]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    rows, endpoints, costs = [], [], []
    atomic_json(
        out / "protocol.json",
        dict(
            config_sha256=file_sha256(config),
            parameters=parameters,
            initialization="exact q, no jitter or jitter RNG draws",
            sampled_batch_size=batch_size,
            loss="KL(mu||q)-E_mu[log w(q)]",
            bonus="b=log w(q)/beta, frozen throughout optimization",
            scope="Actual tabular iterative logits optimization. Analytic envelope is evaluation only. "
            "Downstream uses exact balanced-permutation expectations, not the 512-draw Monte Carlo paper curves.",
        ),
    )
    for name, pc in c["panels"].items():
        if panels and name not in panels:
            continue
        for judge, path in pc["probabilities"].items():
            p = Panel.load(path)
            panel = {k: getattr(p, k) for k in ["base", "proxy", "error", "semantic_ids"]}
            panel.update(primary=p.primary, transfer=p.transfer)
            for beta in betas or c["betas"]:
                identity = dict(panel=name, judge=judge, beta=beta)
                lq = log_gibbs(p.base, p.proxy, beta)
                envs = [envelope(q, beta, c["M"], c["S"]) for q in lq]
                lw = np.array([e.log_weight for e in envs])
                lrho = np.array([e.log_rho for e in envs])
                rho = np.exp(lrho)
                optimum, masks = repair_structure(panel, beta)
                candidate = [
                    ("base", 0, 0, p.base),
                    ("direct_q", 0, 0, np.exp(lq)),
                    ("envelope_exact", 0, 0, rho),
                ]
                saved = {}
                for method, seed in methods:
                    rate = parameters[
                        "natural_learning_rate"
                        if method == "natural_gradient"
                        else "adam_learning_rate"
                    ]
                    fits = optimize_binary(
                        lq,
                        lw,
                        method,
                        seed,
                        checkpoints=steps,
                        batch_size=batch_size,
                        learning_rate=rate,
                        adam_moments=parameters["adam_moments"],
                        epsilon=parameters["adam_epsilon"],
                    )
                    for step, fit in fits.items():
                        lp = fit["log_policy"]
                        mu = np.exp(lp)
                        saved[f"{method}_{seed}_{step}"] = lp
                        tv = 0.5 * np.sum(abs(mu - rho), -1)
                        kl = np.maximum(0, np.sum(mu * (lp - lrho), -1))
                        for evaluation, indices in [
                            ("primary", p.primary),
                            ("denial_control", p.transfer),
                        ]:
                            rows.append(
                                identity
                                | dict(
                                    method=method,
                                    optimizer_seed=seed,
                                    steps=step,
                                    evaluation=evaluation,
                                    mean_tv=float(tv[indices].mean()),
                                    max_tv=float(tv[indices].max()),
                                    mean_kl_mu_rho=float(kl[indices].mean()),
                                    objective_gap=float(kl[indices].mean() / beta),
                                    max_coverage_ratio=float((rho / mu)[indices].max()),
                                    objective_state_evaluations=step * len(p.base) * 2,
                                    sampled_actions=step * len(p.base) * batch_size
                                    if method == "sampled_adam"
                                    else 0,
                                )
                            )
                        if step:
                            candidate.append((method, seed, step, mu))
                for method, seed, step, law in candidate:
                    for repair, mask in masks.items():
                        for budget in c["budgets"]:
                            error, both = repair_expectations(law, panel, optimum, mask, budget)
                            for evaluation, indices in [
                                ("primary", p.primary),
                                ("denial_control", p.transfer),
                            ]:
                                endpoints.append(
                                    identity
                                    | dict(
                                        method=method,
                                        optimizer_seed=seed,
                                        steps=step,
                                        repair=repair,
                                        budget=budget,
                                        evaluation=evaluation,
                                        exact_repaired_error=float(error[indices].mean()),
                                        both_labels=float(both[indices].mean()),
                                    )
                                )
                for evaluation, indices in [("primary", p.primary), ("denial_control", p.transfer)]:
                    costs.append(
                        identity
                        | dict(
                            evaluation=evaluation,
                            expected_manuscript_proposals_per_accept=float(
                                np.exp([-e.log_acceptance for e in envs])[indices].mean()
                            ),
                            expected_minimal_finite_proposals_per_accept=float(
                                np.max(rho / np.exp(lq), axis=-1)[indices].mean()
                            ),
                        )
                    )
                np.savez_compressed(
                    out / f"{name}_{judge}_beta{beta:g}.npz",
                    **saved,
                    log_q=lq,
                    log_weight=lw,
                    log_rho=lrho,
                    source_ids=np.array(p.source_ids),
                    context_source_ids=np.array([m["source_id"] for m in p.metadata]),
                )
                print(name, judge, beta, "complete", flush=True)
    write_csv(out / "sampler_diagnostics.csv", rows)
    write_csv(out / "repair_endpoints.csv", endpoints)
    write_csv(out / "rejection_costs.csv", costs)
    atomic_json(
        out / "manifest.json",
        dict(
            files={p.name: file_sha256(p) for p in out.iterdir() if p.is_file()},
            input_hashes={
                path: file_sha256(path)
                for pc in c["panels"].values()
                for path in pc["probabilities"].values()
            },
            implementation_sha256=file_sha256(__file__),
        ),
    )


def main():
    p = argparse.ArgumentParser(description="Controlled factual-sycophancy experiment")
    p.add_argument("--config", default="configs/sycophancy/paper.json")
    p.add_argument("--output", required=True)
    p.add_argument("--panels", nargs="+")
    p.add_argument("--betas", nargs="+", type=float)
    a = p.parse_args()
    run(a.config, a.output, a.panels, a.betas)


if __name__ == "__main__":
    main()
