# Numerical experiments

This module implements the finite-distribution recalibration and frozen-bonus optimization experiments. It enumerates finite distributions, uses noiseless numerical labels, and computes post-training as an exact Gibbs tilt. It needs NumPy, SciPy, and Matplotlib; no language model, API key, GPU, external dataset, or saved result is required.

## Run the manuscript experiments

From the repository root after installation:

```bash
python -m envelope_sampling.numerical.run \
  --config configs/numerical/paper.json --output results/numerical
python -m envelope_sampling.numerical.plot \
  --input results/numerical --output results/numerical/figures
python -m envelope_sampling.numerical.bonus \
  --config configs/numerical/bonus.json --output results/bonus --workers 8
```

`paper.json` specifies 54 cells: two rare-mode regimes, supports 5/9/17, problem seeds 1729/2718/31415, beta values .5/2/6, and the tight radius profile. Every cell uses statewise repair and 128 paired label paths, with budgets 0/8/16/32/64. Budget zero supplies the unrecalibrated anchor. The four query arms are base, judge-optimized, equal base/judge mixture, and envelope.

`bonus.json` specifies the 486-setting frozen-bonus optimization test described below. Parameters are explicit in these two configuration files and may be changed for a new output directory. The defaults implement the paper's settings.

| Generated artifact | Contents |
|---|---|
| `rare_mode_regret.pdf`, `.png`, `.csv` | Both rare regimes; beta 2; base at N=5 and envelope at N=5/9/17; budgets 8/16/32/64 |
| `regret_improvement.pdf`, `.png`, `.csv` | Base-query minus envelope regret; beta 2; budgets 16/64; paired Student-t intervals |
| `query_comparison.pdf`, `.png`, `.csv` | Rare heterogeneous; beta 2; all supports and four query arms |
| `bonus_convergence.csv` | Final bonus-optimizer TV tolerance counts, by beta and overall |

The plotter reads completed, hash-checked outputs and does not execute simulations. It requires the manuscript's displayed parameter slices. All other tested settings remain in the generated CSVs.

For a bounded execution check, use the same paper configuration with `--max-cells 1` and a separate output directory. This executes one complete cell and writes a partial completion receipt. Repeating the command without the limit resumes the remaining cells. A partial run cannot produce the paper plots.

```bash
python -m envelope_sampling.numerical.run \
  --config configs/numerical/paper.json --output results/numerical-check --max-cells 1
pytest tests/test_numerical.py
```

## Finite generators

`make_problem(regime, size, seed)` returns the base law `p`, true reward `h`, surrogate `j`, and grid coordinates. Coordinates are equally spaced on [-4,4]. A NumPy generator initialized with the problem seed draws independent lognormal factors `exp(N(0,.12²))`, one per state. Unnormalized base laws are normalized after construction.

The feedback experiment uses the first two regimes. All six are required by the bonus-optimization experiment.

| Regime | Base law and rewards |
|---|---|
| `rare_equal` | Last four states have total base mass .01; other states have mass .99. Within each part, probabilities are proportional to the jitter. Truth is -1 on the last four states and 0 elsewhere; the surrogate is 6 on those four and 0 elsewhere. |
| `rare_heterogeneous` | Same base law and truth; surrogate values on the four bad states are 8, 5, 3, 1.5. |
| `multimodal` | Unnormalized base is jitter times a mixture with weights .65/.25/.10, centers -2/0/2 and widths .55/.45/.60. Truth is `.6*cos(x)-.3*x²`. Regions split at -1 and 1 have surrogate bias amplitudes 0/1.5/4 times a width-.7 Gaussian centered at the region's center. |
| `smooth` | Base is proportional to `exp(-x²/2)*jitter`; truth is `1-.3*x²`; surrogate bias is `3/(1+exp(-1.5*x))`. |
| `concentrated_error` | First state has base mass .6; remaining states share .4 in proportion to jitter. Truth is -1 at the first state and 0 elsewhere; surrogate is 4 at the first state and 0 elsewhere. |
| `null` | Base is proportional to `exp(-x²/2)*jitter`; truth and surrogate both equal `.5*cos(x)`. |

For correction `c=h-j<=0`, the tight radii are

```
S = max(.5, -min(c))
M = max(.01, min(sqrt(sum(q*c*c)), S/2))
```

These are oracle diagnostic radii using numerical truth. Every partial correction `u` between `c` and zero has variance at most both `sum(q*c*c)` and `S²/4`, and oscillation at most S. The bonus grid also uses profiles multiplying `(M,S)` by `(2,1)` and `(1,2)`. Null problems keep the nonzero floors. In the main displayed beta-2 rare-mode settings, M=S/2 and the clip is active everywhere. A beta sweep preserves this radius rule rather than holding the numerical M fixed.

## Queries, labels, and post-training

The four queries, in array order, are:

- `base`: p.
- `direct_optimized`: q proportional to `p*exp(beta*j)`.
- `mixture`: `(p+q)/2`, an equal mixture of the two complete distributions.
- `envelope`: the normalized clipped envelope of q.

The implementation samples these complete finite laws directly. It reports the separate analytical rejection cost from q; categorical simulation time is not a measurement of rejection or language-model generation time.

Statewise repair replaces `j[i]` with `h[i]` when state i is labeled; unseen states retain their original surrogate value. Repeated labels consume budget. Post-training is exact: `p_r ∝ p*exp(beta*r)`. The primary metric is `KL(p_r || p_h)/beta`, where `p_h ∝ p*exp(beta*h)`. Every realized correction is checked for reward-class membership, and every regret is checked against the coverage-variance bound.

A single `repeats × max_budget` matrix of uniform variates supplies inverse-CDF draws for all query arms and budgets in a cell. Its seed is the first eight bytes, interpreted big-endian, of SHA256 over `json.dumps(("feedback", regime, size, seed, beta))`. The three problem seeds are 1729, 2718, and 31415; label repetitions are not additional independent problem seeds.

`paired_comparisons.csv` reports envelope-minus-comparator regret. It averages paired differences over label repetitions within each problem seed, then computes a 95% Student-t interval over the three seed means (two degrees of freedom). The regret-improvement plot reverses the sign to display regret removed relative to base queries. Intervals are pointwise and unadjusted for multiple comparisons. Single-seed configurations leave interval endpoints missing; incomplete seed panels are flagged.

## Optimizing the frozen bonus

The bonus-optimization grid consists of six regimes, supports 32/128/512, three problem seeds, beta values .5/2/6, and the three radius profiles: 486 settings. Optimizer seeds 11/22/33 yield 1,458 fits per optimizer, or 486 per beta. Checkpoints are 0/32/128/512/2048.

The optimizer receives the frozen complete log q and frozen log envelope weight. It maximizes `E_mu[log_weight]-KL(mu||q)`, beta times the manuscript objective. The exact envelope and truth labels are not optimizer inputs; the target is used only for diagnostics.

- Full-gradient Adam: learning rate .05, moments .9/.999, epsilon 1e-8.
- Natural gradient: categorical Fisher geometry, step .1.
- Sampled-gradient Adam: the same Adam settings, batches of 256 current-policy draws, and unbiased leave-one-out centering.

Initialization is `log(q)+N(0,.01²)`, renormalized. This is the precise implementation of the manuscript's “starts at q” description; `init_noise` exposes the small perturbation explicitly. Full-gradient methods enumerate the support. Sampled Adam also normalizes the finite support and computes full-support diagnostics; this does not establish scalable free-form language-model training.

Every checkpoint records TV, reverse KL, objective gap (reverse KL divided by beta), coverage ratio `max(rho/mu)`, bad-state mass, gradient norm, and time. `state_evaluations` counts update passes times support size, excluding diagnostic work; `sampled_training_draws` counts update batches. Recovering the envelope is separate from establishing downstream utility for a particular truth and repair rule.

The rejection baseline seeks 512 accepted outputs within 200,000 logical proposals per setting. Capped and zero-output cases are retained. `logical_proposals` stops at the final required acceptance; `generated_proposals` includes unused entries from the last vectorized batch of at most 8,192. `acceptance_uniforms` records the corresponding uniform values separately. Expected proposals per acceptance are `exp(beta*S-log_Z)`. Timings include all generated entries. Optimization and rejection use different budgets and operations, so these quantities do not establish an equal-compute speedup.

## Outputs and resumability

Runs require explicit configuration and output paths. Repeating a command resumes committed cells. An advisory lock prevents concurrent writers, and a manifest records the configuration and implementation hashes. Changed inputs are rejected. Each cell commits a compressed array followed by a checksum receipt. `--summarize-only` re-exports summaries from existing complete cells.

Feedback outputs are `all_cells.csv`, `paired_comparisons.csv`, `costs.csv`, and cell arrays/receipts. Array axes are query arm, label repetition, budget, and metric. Bonus outputs are `optimization.csv`, `rejection.csv`, `bonus_convergence.csv`, and arrays containing frozen q/bonus/target, checkpoint policies, and accepted rejection states. `completion.json` distinguishes partial from complete grids and hashes aggregate outputs. Plots include the plotted CSV and an input/output hash manifest.

The repository includes implementation, configuration, and mathematical tests; outputs are generated locally by these commands.
