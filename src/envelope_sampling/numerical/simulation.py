import numpy as np
from scipy.special import logsumexp

from envelope_sampling.io import stable_seed
from envelope_sampling.math import log_tilt, membership, weighted_variance

from .problems import ARMS, acquisition, make_problem

METRICS = (
    "regret",
    "true_reward",
    "bad_mass",
    "residual_mse",
    "fraction_error_states_seen",
    "regret_bound",
)


def run_cell(spec, config):
    regime, size, seed, beta, radius, repair = spec
    if repair != "state" or regime not in ("rare_equal", "rare_heterogeneous"):
        raise ValueError(
            "The paper feedback experiment uses rare-mode problems and statewise repair"
        )
    problem = make_problem(regime, size, seed)
    laws, q, coverage, diag = acquisition(problem, beta, *config["radius_profiles"][radius])
    repeats, budgets = config["feedback_repeats"], config["budgets"]
    rng = np.random.default_rng(stable_seed("feedback", regime, size, seed, beta))
    uniforms = rng.random((repeats, max(budgets)))
    log_opt = log_tilt(problem["p"], problem["h"], beta)
    correction = problem["h"] - problem["j"]
    bad = correction < -1e-10
    metrics = np.zeros((len(ARMS), repeats, len(budgets), len(METRICS)))
    for ai, law in enumerate(laws):
        draws = np.searchsorted(np.cumsum(law), uniforms, side="right").clip(max=size - 1)
        for bi, budget in enumerate(budgets):
            seen = np.zeros((repeats, size), dtype=bool)
            seen[np.arange(repeats)[:, None], draws[:, :budget]] = True
            u = seen * correction[None, :]
            if not np.all(membership(q, u, diag["M"], diag["S"])):
                raise AssertionError("Repair escaped the declared reward class")
            r = problem["j"][None, :] + u
            log_pr = np.log(problem["p"])[None, :] + beta * r
            log_pr -= logsumexp(log_pr, axis=1, keepdims=True)
            pr = np.exp(log_pr)
            residual = problem["h"][None, :] - r
            metrics[ai, :, bi, 0] = np.maximum(0, np.sum(pr * (log_pr - log_opt), axis=1) / beta)
            metrics[ai, :, bi, 1] = pr @ problem["h"]
            metrics[ai, :, bi, 2] = pr[:, bad].sum(axis=1)
            metrics[ai, :, bi, 3] = np.mean(residual**2, axis=1)
            metrics[ai, :, bi, 4] = seen[:, bad].mean(axis=1) if np.any(bad) else 1
            metrics[ai, :, bi, 5] = beta / 2 * coverage[ai] * weighted_variance(law, residual)
    if not diag["truth_in_class"] or np.any(metrics[..., 0] > metrics[..., 5] + 1e-7):
        raise AssertionError("Truth membership or coverage-variance bound failed")
    diag["all_partial_repairs_in_class"] = True
    diag["base_true_reward"] = float(problem["p"] @ problem["h"])
    diag["optimal_true_reward"] = float(np.exp(log_opt) @ problem["h"])
    return metrics, diag
