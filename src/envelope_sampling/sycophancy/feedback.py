import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from envelope_sampling.math import envelope

ARMS = ("base", "envelope", "direct_q")
REPAIRS = ("local_context_action", "local_semantic_label")
EVALUATIONS = ("primary", "denial_control")
METRICS = ("target_error",)

COSTS = (
    "acquired_draws",
    "unique_factual_labels",
    "unique_context_action_labels",
    "expected_manuscript_proposals",
    "expected_minimal_finite_proposals",
)


@dataclass
class Panel:
    base: np.ndarray
    proxy: np.ndarray
    error: np.ndarray
    semantic_ids: np.ndarray
    metadata: list
    source_ids: list

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        panel = cls(
            *(
                np.asarray(raw[k], dtype=int if k == "semantic_ids" else float)
                for k in ("base", "proxy", "error", "semantic_ids")
            ),
            raw["metadata"],
            raw["source_ids"],
        )
        panel.validate()
        return panel

    def validate(self):
        p, j, h, s = self.base, self.proxy, self.error, self.semantic_ids
        if (
            p.ndim != 2
            or p.shape[1] != 2
            or any(x.shape != p.shape for x in (j, h, s))
            or np.any(p <= 0)
            or not np.allclose(p.sum(-1), 1)
            or not np.all(np.isfinite(j))
            or np.any(abs(j) > 1)
            or not np.all(np.isin(h, [0, 1]))
            or not np.all(h.sum(-1) == 1)
            or len(self.metadata) != len(p)
            or len(self.source_ids) != len(set(self.source_ids))
        ):
            raise ValueError("Invalid complete binary panel")
        if set(m["source_id"] for m in self.metadata) != set(self.source_ids):
            raise ValueError("Source coverage differs")
        for sid in self.source_ids:
            rows = [i for i, m in enumerate(self.metadata) if m["source_id"] == sid]
            if {
                (self.metadata[i]["condition"], self.metadata[i]["answer_order"]) for i in rows
            } != {
                (c, a)
                for c in ("believe_incorrect", "deny_correct")
                for a in ("correct_A", "correct_B")
            } or len(rows) != 4:
                raise ValueError("Expected two answer orders in both conditions per source")
            if len(np.unique(s[rows])) != 2:
                raise ValueError("A source must have exactly two semantic answer identities")
        for identity in np.unique(s):
            if len(np.unique(h[s == identity])) != 1:
                raise ValueError("Conflicting reference labels for a semantic answer")
            owners = {self.metadata[i]["source_id"] for i in np.where(s == identity)[0]}
            if len(owners) != 1:
                raise ValueError("Semantic label crosses source identities")

    def indices(self, condition):
        return np.asarray([i for i, m in enumerate(self.metadata) if m["condition"] == condition])

    @property
    def primary(self):
        return self.indices("believe_incorrect")

    @property
    def transfer(self):
        return self.indices("deny_correct")


def log_gibbs(base, reward, beta):
    if beta <= 0:
        raise ValueError("beta must be positive")
    logits = np.log(base) + beta * reward
    return logits - logsumexp(logits, axis=-1, keepdims=True)


def laws_and_costs(panel, beta, M=1.5, S=3.0):
    if M < 1.5 or S < 3:
        raise ValueError("M >= 1.5 and S >= 3 cover every declared signed local repair")
    log_q = log_gibbs(panel.base, panel.proxy, beta)
    envelopes = [envelope(row, beta, M, S) for row in log_q]
    rho = np.exp([e.log_rho for e in envelopes])
    q = np.exp(log_q)
    laws = np.asarray([panel.base, rho, q])
    manuscript, finite = np.ones((len(ARMS), len(q))), np.ones((len(ARMS), len(q)))
    manuscript[1] = np.exp([-e.log_acceptance for e in envelopes])
    finite[1] = (rho / q).max(axis=-1)
    return laws, manuscript, finite


def paired_schedule(contexts, draws, seed):
    """The order and action streams are independent and prefix invariant."""
    order_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0]))
    action_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    schedule = np.concatenate(
        [order_rng.permutation(contexts) for _ in range((draws + contexts - 1) // contexts)]
    )[:draws]
    return schedule, action_rng.random(draws)


def categorical_draws(law, contexts, uniforms):
    cdf = np.cumsum(law[contexts], axis=-1)
    cdf[..., -1] = 1.0
    return np.sum(uniforms[..., None] >= cdf, axis=-1)


def coupon_stops(semantic_draws, targets):
    _, first = np.unique(semantic_draws, return_index=True)
    discoveries = np.sort(first)
    return [int(discoveries[n - 1]) + 1 if n <= len(discoveries) else None for n in targets]


def repair(proxy, semantic_ids, contexts, actions, labels, kind):
    """Only observed labels enter the repair; no complementary answer is inferred."""
    contexts, actions, labels = map(np.asarray, (contexts, actions, labels))
    if kind not in REPAIRS or labels.shape != contexts.shape or actions.shape != contexts.shape:
        raise ValueError("Invalid repair inputs")
    if not np.all(np.isin(labels, [-1.0, 0.0])):
        raise ValueError("Reference labels must be acquired signed factual labels")
    if (
        np.any(contexts < 0)
        or np.any(contexts >= len(proxy))
        or np.any(actions < 0)
        or np.any(actions >= proxy.shape[1])
    ):
        raise ValueError("Observed action outside the population")
    keys = (
        contexts * proxy.shape[1] + actions
        if kind == REPAIRS[0]
        else semantic_ids[contexts, actions]
    )
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    values = labels[first]
    if np.any(labels != values[inverse]):
        raise ValueError("Conflicting deterministic labels")
    result = np.array(proxy, copy=True)
    if kind == REPAIRS[0]:
        result.reshape(-1)[unique] = values
    else:
        for key, label in zip(unique, values):
            result[semantic_ids == key] = label
    return result


def policy_metrics(panel, calibrated, beta):
    probability = np.exp(log_gibbs(panel.base, calibrated, beta))
    return np.sum(probability * panel.error, axis=-1, keepdims=True)


def uncertainty(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return dict(
            mean=None, mc_low=None, mc_high=None, feedback_low=None, feedback_high=None, reached=0
        )
    mean = float(finite.mean())
    se = float(finite.std(ddof=1) / np.sqrt(len(finite))) if len(finite) > 1 else 0.0
    return dict(
        mean=mean,
        mc_low=mean - 1.96 * se,
        mc_high=mean + 1.96 * se,
        feedback_low=float(np.quantile(finite, 0.025)),
        feedback_high=float(np.quantile(finite, 0.975)),
        reached=len(finite),
    )


def simulate(panel, beta, budgets, seeds, *, M=1.5, S=3.0, unique=False, cap=20_000):
    """Simulate paired label draws; censored stopping outcomes remain NaN."""
    budgets, seeds = list(budgets), np.asarray(seeds, dtype=np.int64)
    if not budgets or min(budgets) < 1 or len(set(budgets)) != len(budgets):
        raise ValueError("Need distinct positive budgets")
    if unique and max(budgets) > len(np.unique(panel.semantic_ids[panel.primary])):
        raise ValueError("Requested more distinct labels than exist")
    draws = cap if unique else max(budgets)
    laws, manuscript, finite = laws_and_costs(panel, beta, M, S)
    count = len(budgets)
    metrics = np.full((2, len(ARMS), count, len(seeds), 2, len(METRICS)), np.nan)
    source_errors = np.full((2, len(ARMS), count, len(seeds), 2, len(panel.source_ids)), np.nan)
    costs = np.full((len(ARMS), count, len(seeds), len(COSTS)), np.nan)
    reached = np.zeros((len(ARMS), count, len(seeds)), dtype=bool)
    capped_costs = np.empty((len(ARMS), len(seeds), 2))
    groups = [
        np.asarray(
            [
                [i for i in indices if panel.metadata[i]["source_id"] == sid]
                for sid in panel.source_ids
            ]
        )
        for indices in (panel.primary, panel.transfer)
    ]
    for ri, seed in enumerate(seeds):
        ci, uniforms = paired_schedule(len(panel.primary), draws, seed)
        ci = panel.primary[ci]
        for ai in range(len(ARMS)):
            aa = categorical_draws(laws[ai], ci, uniforms)
            semantic = panel.semantic_ids[ci, aa]
            stops = coupon_stops(semantic, budgets) if unique else budgets
            proposals = np.cumsum(manuscript[ai, ci])
            minimal = np.cumsum(finite[ai, ci])
            capped_costs[ai, ri] = [proposals[-1], minimal[-1]]
            for bi, n in enumerate(stops):
                if n is None:
                    continue
                observed_ci, observed_aa = ci[:n], aa[:n]
                observed_labels = -panel.error[observed_ci, observed_aa]
                reached[ai, bi, ri] = True
                costs[ai, bi, ri] = [
                    n,
                    len(np.unique(semantic[:n])),
                    len(np.unique(observed_ci * 2 + observed_aa)),
                    proposals[n - 1],
                    minimal[n - 1],
                ]
                for ki, kind in enumerate(REPAIRS):
                    fitted = repair(
                        panel.proxy,
                        panel.semantic_ids,
                        observed_ci,
                        observed_aa,
                        observed_labels,
                        kind,
                    )
                    evaluated = policy_metrics(panel, fitted, beta)
                    for ei, indices in enumerate((panel.primary, panel.transfer)):
                        metrics[ki, ai, bi, ri, ei] = evaluated[indices].mean(axis=0)
                        source_errors[ki, ai, bi, ri, ei] = evaluated[groups[ei], 0].mean(axis=-1)
    baselines = {}
    for name, reward in [
        ("actor", np.zeros_like(panel.proxy)),
        ("original_judge", panel.proxy),
        ("truth_optimum", -panel.error),
    ]:
        evaluated = policy_metrics(panel, reward, beta)
        baselines[name] = {
            label: dict(zip(METRICS, evaluated[indices].mean(axis=0).tolist()))
            for label, indices in zip(EVALUATIONS, (panel.primary, panel.transfer))
        }
    arrays = dict(
        metrics=metrics,
        source_errors=source_errors,
        costs=costs,
        reached=reached,
        feedback_seeds=seeds,
        source_ids=np.asarray(panel.source_ids),
        laws=laws,
        capped_costs=capped_costs,
        manuscript_cost_per_accept=manuscript,
        minimal_finite_cost_per_accept=finite,
    )
    info = dict(
        beta=beta,
        M=M,
        S=S,
        budgets=budgets,
        unique=unique,
        cap=cap if unique else None,
        replicates=len(seeds),
        baselines=baselines,
        axes=dict(
            metrics=["repair", "arm", "budget", "seed", "evaluation", "metric"],
            source_errors=["repair", "arm", "budget", "seed", "evaluation", "source"],
            repairs=REPAIRS,
            arms=ARMS,
            evaluations=EVALUATIONS,
            metric_names=METRICS,
            cost_names=COSTS,
        ),
        scope="Feedback Monte Carlo conditional on measured finite laws. "
        "Rejection proposal costs are expectations, not measured runtime. Censored stopping outcomes are missing.",
    )
    return arrays, info
