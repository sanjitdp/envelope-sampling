import numpy as np

from envelope_sampling.math import log_envelope_weights


def log_acceptance(logq, beta, M, S):
    return np.minimum(
        0.0, log_envelope_weights(np.asarray(logq, dtype=float), beta, M, S)[0] - beta * S
    )


def calibrate_clip(logq, *, beta=10.0, M=1.0, alpha=0.8, bounds=(2.0, 256.0)):
    if not 0 < alpha < 1 or M <= 0 or beta <= 0 or len(logq) < 2:
        raise ValueError("Invalid independent calibration design")
    low, high = map(float, bounds)
    if not 0 < low < high:
        raise ValueError("Invalid clip interval")

    def rate(s):
        return float(np.exp(log_acceptance(logq, beta, M, s)).mean())

    if not rate(high) <= alpha <= rate(low):
        raise ValueError(
            f"Target alpha={alpha} outside achievable calibration range [{rate(high)}, {rate(low)}]"
        )
    for _ in range(80):
        mid = (low + high) / 2
        if rate(mid) > alpha:
            low = mid
        else:
            high = mid
    S = (low + high) / 2
    return {
        "M": M,
        "S": S,
        "beta": beta,
        "target_acceptance": alpha,
        "calibration_acceptance": rate(S),
    }


def select(proposals, radius, seed, required=1):
    probabilities = log_acceptance(
        [r["teacher_log_probability"] for r in proposals], radius["beta"], radius["M"], radius["S"]
    )
    uniforms = np.random.default_rng(seed).random(len(proposals))
    accepted = np.log(uniforms) <= probabilities
    indices = np.flatnonzero(accepted)[:required].tolist()
    return {
        "selected": [proposals[i] for i in indices],
        "indices": indices,
        "shortfall": max(0, required - len(indices)),
        "proposals": len(proposals),
        "coins": uniforms.tolist(),
        "log_acceptance": probabilities.tolist(),
        "accepted": accepted.tolist(),
        "radius": radius,
        "seed": seed,
    }


def feedback_layout(ids, budget):
    if not ids or type(budget) is not int or budget < 0:
        raise ValueError("Need a nonnegative feedback budget and a nonempty source panel")
    if budget <= len(ids):
        return [(pid, 1) for pid in ids[:budget]]
    if budget % len(ids):
        raise ValueError("Larger budgets must allocate equal draws per source")
    return [(pid, budget // len(ids)) for pid in ids]
