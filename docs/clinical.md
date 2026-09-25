# Clinical note experiments

The clinical workflow generates notes, acquires reference feedback, repairs an auditor rubric, performs offline DPO, and evaluates the resulting actors. This release includes code, prompts, and source-data identities. It contains no measured results, generated notes, trained checkpoints, or repaired rubrics.

## Execution

From the repository root after installing the `clinical` extra:

```bash
python -m envelope_sampling.clinical plan --config configs/clinical/paper.json
python -m envelope_sampling.clinical prepare --output runs/clinical/data --cache data/clinical
python -m envelope_sampling.clinical run-grid \
  --config configs/clinical/paper.json \
  --grid configs/clinical/primary.json \
  --output runs/clinical --cache data/clinical
python -m envelope_sampling.clinical report \
  --input runs/clinical --output runs/clinical/report
python -m envelope_sampling.clinical plot \
  --input runs/clinical/report --output runs/clinical/plots
```

`plan` loads no models and makes no API calls. `prepare` fetches the pinned public data. `run` executes one configuration; `run-grid` executes an explicit list sequentially on the configured device. The primary list has three seeds × two query arms, with untrained and 32/64/128-update endpoints. Use `controls.json` in a separate output root for the acceptance-target, direct-q-query, and no-recalibration controls. `ablations.json` specifies the optimizer-only controls, with acquisition seed 101 and optimizer seeds 404/505. These manifests do not expand into a Cartesian search or select cells based on their outcomes.

The plots read only newly generated report tables. Multiple report directories may be passed after `plot --input`, for example to combine primary and acceptance-target controls. Output names describe the comparison: `optimization_strength`, `per_seed_reference`, `per_seed_judge`, and `acceptance_targets`. Missing panels are labeled and recorded; no measurements are filled in. CSV subsets are written as `optimization_strength.csv` and `query_comparison.csv`.

All experiment parameters are in JSON. Defaults match the manuscript: pinned Qwen3 models, n=8 feedback, M=1, envelope β=10, α=.8, and the stated training/evaluation sizes. Seeds, update counts, draw counts, feedback budget, radius, model identifiers/revisions, optimizer parameters, and acceptance target can be changed. Use a new output root for changed immutable inputs. `pool_seeds` declares the exact acquisition-seed set required for a pooled estimate; update it when changing seeds. The source panel remains the fixed disjoint ACI split in `assets/clinical/split.json`.

Credentials belong in the environment (`OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`), not in configuration files or artifacts. `max_api_calls` caps physical generation attempts, including failed attempts, across one output root. Token-count requests are recorded separately. The cap is not a dollar estimate. `--cache-only` forbids new reference/editor calls but still permits local model computation and downloads. The fresh primary grid is a substantial GPU/API job; the CPU tests do not claim to validate its runtime or memory requirements on every device.

## Data and generation

ACI-Bench is pinned to `b909b2bb9cf1d19de08df15cddde7bd0179665e4`, with a SHA256 for `data/challenge_data/train.json`. Sixteen encounters supply the preference pool and feedback, and sixteen disjoint encounters form the evaluation panel. All come from the official training split. Gold notes never enter prompts, feedback, preference ranking, or evaluation. Encounter hashes and the eight feedback-source hashes are fixed in the input split. ACI-Bench is CC BY 4.0; see `THIRD_PARTY_NOTICES.md`.

The default actor is Qwen/Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c`; the auditor is Qwen/Qwen3-8B at `b968826d9c46dd6066d109eabc6255188de91218`. Both disable thinking in the chat template. The actor runs in BF16 on CUDA and samples at temperature 1 from the full categorical distribution, with at most 2,048 response tokens. Probabilities sum response-token log probabilities, including sampled EOS. Cache-based generation probabilities, teacher-forced probabilities, and their difference are saved. BF16/cache arithmetic can differ, so operational rejection probabilities are not certified exact sequence densities.

The original scribe, auditor, reference rubric, numeric-vitals clarification, and evidence-grounded editor instructions are supplied as input assets. The original auditor greedily emits nine integer components in {0,1,2}; `original_reward` is their sum divided by 18. `own_reward` uses the accepted replacement rubric with the same nine-field scoring interface. An unchanged rubric uses the exact original prompt, including its suffix. No-feedback recalibration keeps it unchanged without an editor request.

The reference defaults to GPT-5.6 Terra, low reasoning effort, strict JSON, and batches of four opaque note IDs. It returns quality and useful completeness in [0,1], factual-error counts, unsupported-claim counts, and invented numeric vital counts. Severe fabrication means at least three invented numeric vital values. Qualitative “normal” findings can be unsupported claims without being invented numeric measurements. Model judgments are not physician-certified clinical accuracy.

## Acquisition and repair

The natural preference pool contains 16 original-actor notes for each of 16 training encounters. A proposal policy q is trained for 64 updates against the original auditor. The base query uses the first base-model note of a 32-draw stream. The envelope query uses a distinct 32-draw q stream and selects the first accepted note for each feedback encounter. The direct-q control uses the first q proposal. No query normalizes weights over a finite candidate pool.

The envelope uses `envelope_sampling.math.log_envelope_weights` with primary M=1 and β=10. Sixteen independent calibration draws per encounter determine S in [2,256] by bisection to empirical mean acceptance α=.8; the acceptance-target control uses α=.5. A proposal is accepted when `log(U) <= log_weight - βS`, with independent seeded uniforms. Calibration acceptance is an estimate, not a guarantee for fresh proposals. Infeasible bounds and proposal exhaustion leave an explicit incomplete cell; there is no replacement seed or fallback query.

At the default n=8, feedback consists of one note from each of eight training encounters. Smaller budgets use the first sources in the fixed ordering. Larger budgets must allocate equal numbers of notes to all feedback sources. This makes budget changes explicit without selecting examples by reference scores.

The editor defaults to GPT-5.6 Sol, low reasoning effort, an 80,000-token input cap, and 4,096-token output cap. It receives transcripts, notes, component scores, and reference annotations. Each substantive change must cite supplied evidence of a discrepancy or factual problem. Agreeing, error-free examples alone cannot justify repairs. Demonstrated discrepancies may be generalized into broader rules. The editor returns a complete replacement rubric and a cited change list.

Schema, citation, discrepancy, and size checks reject invalid outputs. They do not prove that every natural-language rule is semantically warranted; saved evidence and rubrics remain reviewable. `strict_editor_limits: false` permits the documented broader 15,000-character rubric cap while preserving evidence constraints. `true` enforces the compact 4,000-character rubric, at most four changes, and shorter fields. The manuscript protocol used the relaxed prose limits for recovery calls. The release retains this distinction as an explicit parameter, without bundling any resulting edits.

## Post-training

Training performs actual offline DPO. Every edited judge regrades the same natural preference pool. Unique responses within each encounter are sorted by descending reward with a deterministic ID tie break. Best versus worst and second best versus second worst yield two comparisons per encounter. Gaps above .01 have preference target 1; exact ties have target .5. Smaller positive gaps are rejected as outside the declared comparison rule. Reference scores do not rank preferences.

For current response log-probability margin dθ and frozen original-actor margin d0, the loss is binary cross entropy with logit `.1 * (dθ - d0)` and the soft target. The .1 DPO coefficient is distinct from envelope β=10. Each update samples two comparison slots with replacement, averages losses, and takes one AdamW step at learning rate 2e-5, zero weight decay, constant schedule, and gradient-norm clipping at 1. LoRA rank 8, scaling 16, and zero dropout target attention q/k/v/o projections. Response likelihoods are sums without length normalization. The requested 32/64/128 checkpoints share a trajectory, including optimizer and RNG continuation. Finite offline DPO is not an exact exponential reward tilt.

## Evaluation and uncertainty

Default endpoints contain four notes for each of the sixteen held-out encounters. Generation streams are paired across arms. The same original-actor T=0 notes are shared across cells and scored under every accepted rubric. Each endpoint records original/own auditor scores, reference metrics, and token counts. Reports reject missing notes or unexpected encounter identities; cell metadata declares the expected panel and draw count.

Pooling requires the exact `pool_seeds` set and optimizer seed equal to acquisition seed. Optimizer-only controls stay separate. Feedback budgets and M/α settings stay separate. The shared T=0 notes count once, regardless of reuse. Within-seed intervals use 2,000 percentile bootstrap replicates over encounter means, with seed 2026091901. Pooled replicates independently resample seed identities and encounter identities, crossing their selected indices while keeping each encounter's notes together. Contrasts use paired differences. These are pointwise intervals without multiplicity correction; missing data are never imputed.

## Restart behavior

A file lock prevents conflicting pipeline writers in one output root. Frozen contracts bind prompts, examples, model revisions, adapter hashes, and generation settings. Generation shards have content hashes and validated note identities. Local-grade caches verify expanded prompts and consistency between component scores and normalized reward. API responses are cached by exact request identity.

Training atomically saves LoRA weights, Adam state, comparison-sampling RNG, Python RNG, and torch/CUDA RNG every eight updates and at requested checkpoints. Restarting the same command resumes the last committed state; an interruption can repeat up to seven updates. An interrupted adapter export can be reconstructed from its committed trainer state. Choose the complete checkpoint list before starting and preserve the frozen configuration.

Persistent files survive a process exit when the disk survives. They do not automatically relaunch a Python process after a server reboot; that requires a service or scheduler. Fresh runs are algorithm-faithful implementations, not a guarantee of bit-identical historical GPU RNG or closed-model API responses.

## Legacy prompt coverage

The legacy Qwen2.5/Claude reference and editor prompts are included as input text only. Original encounter identities, seed, update count, optimizer and LoRA settings, listwise candidate count, M/S, and raw generations/grades were unavailable. No legacy training protocol or result is reconstructed from those missing details.

## CPU validation

```bash
pytest -q tests/test_clinical.py
```

Tests use synthetic data and tiny CPU fixtures for envelope acceptance, tie handling, response/EOS likelihood masking, crossed bootstraps, panel completeness, shared-anchor accounting, prompt/score cache integrity, a mocked full stage sequence with restart and corruption detection, configurable parameters, and fresh-report plotting. They load no Qwen weights and call no reference/editor model. Large-model training and fresh API grading were not run while constructing this release.
