from __future__ import annotations

import time

import numpy as np
from scipy.special import logsumexp


def objective_and_gradient(logits, log_q, log_weight):
    """Return the minimized negative objective and its ordinary logit gradient."""
    log_pi = np.asarray(logits, dtype=float) - logsumexp(logits)
    pi = np.exp(log_pi)
    residual = log_pi - log_q - log_weight
    loss = float(pi @ residual)
    return loss, pi * (residual - loss), log_pi


def optimize_bonus(
    log_q,
    log_weight,
    *,
    steps=(0, 32, 128, 512, 2048),
    method="adam",
    learning_rate=0.05,
    seed=11,
    init_noise=0.01,
    batch_size=256,
):
    """Optimize E[log_weight] - KL(policy || q) using frozen q and bonus."""
    log_q = np.asarray(log_q, dtype=np.float64)
    log_weight = np.asarray(log_weight, dtype=np.float64)
    if log_q.ndim != 1 or log_weight.shape != log_q.shape:
        raise ValueError("Expected matching one-dimensional laws and bonuses")
    if not np.all(np.isfinite(log_q)) or not np.all(np.isfinite(log_weight)):
        raise ValueError("This optimizer requires finite positive-support laws")
    if not np.isclose(logsumexp(log_q), 0, atol=1e-10):
        raise ValueError("q must already be a complete normalized law")
    steps = tuple(sorted(set(int(s) for s in steps)))
    if not steps or steps[0] < 0 or learning_rate <= 0 or init_noise < 0:
        raise ValueError("Invalid iteration schedule or optimizer parameters")
    if method not in ("adam", "natural_gradient", "sampled_adam"):
        raise ValueError(method)
    if method == "natural_gradient" and learning_rate >= 1:
        raise ValueError("Use a genuine iterative natural-gradient step below one")
    if batch_size < 2:
        raise ValueError("Leave-one-out gradients require batch_size >= 2")
    rng = np.random.default_rng(seed)
    logits = log_q.copy() + rng.normal(0, init_noise, len(log_q))
    logits -= logsumexp(logits)
    first_moment = np.zeros_like(logits)
    second_moment = np.zeros_like(logits)
    records = {}
    started = time.perf_counter()
    for step in range(steps[-1] + 1):
        loss, gradient, log_pi = objective_and_gradient(logits, log_q, log_weight)
        if step in steps:
            records[step] = {
                "log_policy": log_pi.copy(),
                "objective": -loss,
                "gradient_norm": float(np.linalg.norm(gradient)),
                "seconds": time.perf_counter() - started,
                "support_size": len(log_q),
                "state_evaluations": step * len(log_q),
                "sampled_training_draws": step * batch_size if method == "sampled_adam" else 0,
            }
        if step == steps[-1]:
            break
        if method == "natural_gradient":
            residual = log_pi - log_q - log_weight
            logits -= learning_rate * (residual - np.exp(log_pi) @ residual)
        else:
            if method == "sampled_adam":
                indices = rng.choice(len(log_q), size=batch_size, p=np.exp(log_pi))
                residual = log_pi[indices] - log_q[indices] - log_weight[indices]
                centered = (residual - residual.mean()) * batch_size / (batch_size - 1)
                gradient = np.bincount(indices, weights=centered, minlength=len(log_q)) / batch_size
            first_moment = 0.9 * first_moment + 0.1 * gradient
            second_moment = 0.999 * second_moment + 0.001 * gradient**2
            corrected_m = first_moment / (1 - 0.9 ** (step + 1))
            corrected_v = second_moment / (1 - 0.999 ** (step + 1))
            logits -= learning_rate * corrected_m / (np.sqrt(corrected_v) + 1e-8)
        logits -= logsumexp(logits)
    return records
