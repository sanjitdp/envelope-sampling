from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


def log_tilt(base, reward, beta):
    base = np.asarray(base, dtype=float)
    reward = np.asarray(reward, dtype=float)
    if beta <= 0 or np.any(base < 0) or not np.isclose(base.sum(), 1):
        raise ValueError("Need beta > 0 and a normalized nonnegative base")
    with np.errstate(divide="ignore"):
        logits = np.log(base) + beta * reward
    return logits - logsumexp(logits, axis=-1, keepdims=True)


def log_envelope_weights(log_probability, beta, M, S):
    """Return log weights, radii, and clipping flags without normalizing a sample pool."""
    lp = np.asarray(log_probability, dtype=float)
    if beta <= 0 or M < 0 or S < 0 or not np.isfinite(S):
        raise ValueError("Need beta > 0, M >= 0, and finite S >= 0")
    if np.any(np.isnan(lp)) or np.any(lp > 1e-12):
        raise ValueError("Log probabilities must be <= 0")
    lp = np.minimum(lp, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_one_minus = np.log(-np.expm1(lp))
        log_scale = np.log(M) - 0.5 * (lp + log_one_minus)
        if M == 0:
            sigma = np.zeros_like(lp)
        else:
            sigma = np.exp(np.minimum(log_scale, np.log(S))) if S else np.zeros_like(lp)
        clipped = (sigma >= S * (1 - 1e-12)) if S else np.ones(lp.shape, dtype=bool)
        lw = -np.logaddexp(lp, log_one_minus - beta * sigma)
    return lw, sigma, clipped


@dataclass(frozen=True)
class Envelope:
    log_q: np.ndarray
    log_bar: np.ndarray
    log_rho: np.ndarray
    log_weight: np.ndarray
    sigma: np.ndarray
    clip_active: np.ndarray
    log_z: float
    log_acceptance: float


def envelope(log_q, beta, M, S):
    log_q = np.asarray(log_q, dtype=float)
    if log_q.ndim != 1 or not np.isclose(logsumexp(log_q), 0, atol=1e-10):
        raise ValueError("envelope() requires a complete normalized finite law")
    lw, sigma, clip = log_envelope_weights(log_q, beta, M, S)
    lb = log_q + lw
    lz = float(logsumexp(lb))
    return Envelope(log_q, lb, lb - lz, lw, sigma, clip, lz, lz - beta * S)


def weighted_variance(probability, values):
    probability = np.asarray(probability)
    values = np.asarray(values)
    mean = np.sum(probability * values, axis=-1, keepdims=True)
    return np.sum(probability * (values - mean) ** 2, axis=-1)


def membership(q, perturbation, M, S, tolerance=1e-10):
    perturbation = np.asarray(perturbation)[..., np.asarray(q) > 0]
    q = np.asarray(q)[np.asarray(q) > 0]
    variance = weighted_variance(q, perturbation)
    oscillation = np.ptp(perturbation, axis=-1)
    return (variance <= M * M + tolerance) & (oscillation <= S + tolerance)


def coverage(log_bar, log_rho):
    support = np.isfinite(log_bar)
    return float(np.exp(np.max(np.asarray(log_bar)[support] - np.asarray(log_rho)[support])))


def regret(log_policy, log_optimal, beta):
    """J_h(pi_h)-J_h(policy) = KL(policy || pi_h)/beta."""
    log_policy = np.asarray(log_policy)
    probability = np.exp(log_policy)
    difference = np.zeros_like(log_policy)
    np.subtract(log_policy, log_optimal, out=difference, where=probability > 0)
    return np.maximum(0, np.sum(probability * difference, axis=-1) / beta)


def rejection_sample(env, beta, S, n, rng, max_proposals=10_000_000):
    """Return draws and consumed proposal-prefix length; batched RNG may draw more."""
    q = np.exp(env.log_q)
    accepted = []
    proposals = 0
    while len(accepted) < n and proposals < max_proposals:
        batch = min(max(1024, (n - len(accepted)) * 4), max_proposals - proposals)
        draws = rng.choice(len(q), batch, p=q)
        keep = np.log(rng.random(batch)) <= env.log_weight[draws] - beta * S
        hit = np.flatnonzero(keep)
        need = n - len(accepted)
        if len(hit) >= need:
            proposals += int(hit[need - 1]) + 1
            accepted.extend(draws[hit[:need]].tolist())
        else:
            proposals += batch
            accepted.extend(draws[keep].tolist())
    if len(accepted) != n:
        raise RuntimeError(f"Only {len(accepted)}/{n} acceptances in {proposals} proposals")
    return np.asarray(accepted), proposals
