import numpy as np
from scipy.special import logsumexp

from envelope_sampling.math import envelope, log_tilt, membership

ARMS = ("base", "direct_optimized", "mixture", "envelope")
REGIMES = ("rare_equal", "rare_heterogeneous", "multimodal", "smooth", "concentrated_error", "null")


def make_problem(regime, size, seed):
    if regime not in REGIMES or size < 5:
        raise ValueError("Expected a known regime and at least five states")
    rng = np.random.default_rng(seed)
    x = np.linspace(-4, 4, size)
    jitter = rng.lognormal(0, 0.12, size)
    if regime in ("rare_equal", "rare_heterogeneous"):
        p = jitter / jitter.sum() * 0.99
        p[-4:] = 0.01 * jitter[-4:] / jitter[-4:].sum()
        p[:-4] *= 0.99 / p[:-4].sum()
        h = np.zeros(size)
        h[-4:] = -1
        j = h.copy()
        j[-4:] = 6 if regime == "rare_equal" else np.array([8, 5, 3, 1.5])
    elif regime == "multimodal":
        p = (
            0.65 * np.exp(-0.5 * ((x + 2) / 0.55) ** 2)
            + 0.25 * np.exp(-0.5 * (x / 0.45) ** 2)
            + 0.1 * np.exp(-0.5 * ((x - 2) / 0.6) ** 2)
        ) * jitter
        h = 0.6 * np.cos(x) - 0.3 * x * x
        group = np.digitize(x, [-1, 1])
        shape = np.exp(-0.5 * ((x - np.array([-2, 0, 2])[group]) / 0.7) ** 2)
        j = h + np.array([0, 1.5, 4])[group] * shape
    elif regime == "smooth":
        p = np.exp(-0.5 * x * x) * jitter
        h = 1 - 0.3 * x * x
        j = h + 3 / (1 + np.exp(-1.5 * x))
    elif regime == "concentrated_error":
        p = jitter / jitter.sum() * 0.4
        p[0] = 0.6
        p[1:] *= 0.4 / p[1:].sum()
        h = np.zeros(size)
        h[0] = -1
        j = h.copy()
        j[0] = 4
    else:
        p = np.exp(-0.5 * x * x) * jitter
        h = 0.5 * np.cos(x)
        j = h.copy()
    p /= p.sum()
    return {"p": p, "h": h, "j": j, "x": x}


def valid_radii(q, correction):
    """Oracle radii containing every coordinatewise partial repair."""
    if np.any(correction > 1e-12):
        raise ValueError("Corrections must be nonpositive")
    s = max(0.5, float(-correction.min()))
    m = max(0.01, min(float(np.sqrt(q @ correction**2)), s / 2))
    return m, s


def acquisition(problem, beta, m_multiplier=1.0, s_multiplier=1.0):
    if m_multiplier < 1 or s_multiplier < 1:
        raise ValueError("Radius profiles must preserve the valid repair class")
    q = np.exp(log_tilt(problem["p"], problem["j"], beta))
    correction = problem["h"] - problem["j"]
    m0, s0 = valid_radii(q, correction)
    m, s = m0 * m_multiplier, s0 * s_multiplier
    env = envelope(np.log(q), beta, m, s)
    laws = np.stack(
        [
            problem["p"],
            q,
            0.5 * problem["p"] + 0.5 * q,
            np.exp(env.log_rho),
        ]
    )
    coverage = np.exp(np.max(env.log_bar[None, :] - np.log(laws), axis=1))
    diagnostics = {
        "M": m,
        "S": s,
        "M_min_valid": m0,
        "S_min_valid": s0,
        "envelope_tv_from_q": float(0.5 * np.abs(laws[-1] - q).sum()),
        "q_bad_mass": float(q[correction < -1e-10].sum()),
        "clip_fraction_states": float(env.clip_active.mean()),
        "clip_mass_q": float(q @ env.clip_active),
        "log_Z": env.log_z,
        "log_acceptance": env.log_acceptance,
        "rejection_proposals_per_label": float(np.exp(-env.log_acceptance)),
        "importance_ess_fraction": float(
            np.exp(2 * env.log_z - logsumexp(np.log(q) + 2 * env.log_weight))
        ),
        "truth_in_class": bool(membership(q, correction, m, s)),
        "coverage_by_arm": dict(zip(ARMS, map(float, coverage))),
    }
    return laws, q, coverage, diagnostics
