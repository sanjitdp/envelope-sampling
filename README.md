# Envelope sampling

Code for **How to Post-Train on a Surrogate: Envelope Sampling Mitigates Reward Hacking**.

This repository implements the experiments in the paper: clinical note generation, controlled factual sycophancy, finite-distribution simulations, and comparisons with direct proposal sampling and optimization of the envelope bonus. Parameters are configurable; the supplied configurations use the paper's settings.

All implementation is in [`src/envelope_sampling`](src/envelope_sampling). The repository contains code, configurations, prompts, fixed factual inputs, and data split definitions. It contains no experiment results, measured probability panels, trained checkpoints, or API responses.

## Installation

Use Python 3.10 or later on Linux or macOS. GPU commands assume Linux/CUDA. Install from the full checkout and run commands from its root; the top-level assets and configurations are required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
```

The default dependencies are NumPy, SciPy, and Matplotlib. They suffice for the numerical experiments and for analyzing outputs produced by the model experiments.

Fresh clinical and sycophancy runs require different model-library versions, so install their extras in separate environments:

```bash
python -m venv .venv-clinical
.venv-clinical/bin/python -m pip install -e '.[clinical]'

python -m venv .venv-measurement
.venv-measurement/bin/python -m pip install -e '.[measurement]'
```

The extras pin the model-library versions, and the experiment inputs pin model revisions. Use a PyTorch build compatible with your CUDA installation. Do not combine the two model extras in one environment.

## Numerical experiments

No models, datasets, API key, or GPU are required.

```bash
python -m envelope_sampling.numerical.run \
  --config configs/numerical/paper.json --output results/numerical
python -m envelope_sampling.numerical.plot \
  --input results/numerical --output results/numerical/figures

python -m envelope_sampling.numerical.bonus \
  --config configs/numerical/bonus.json --output results/numerical-bonus --workers 8
```

The feedback experiment uses the two rare-mode generators, supports 5/9/17, three problem seeds, optimization pressures .5/2/6, and 128 paired label paths at budgets 0/8/16/32/64. It compares base, envelope, direct-proposal, and equal base/proposal-mixture queries. Reward repair is statewise; post-training is the exact Gibbs tilt.

The bonus experiment uses all six numerical generators, supports 32/128/512, three radius profiles, three problem seeds, and three optimizer seeds. It compares full-gradient Adam, sampled-gradient Adam, and natural gradient against the exact envelope and rejection sampling, recording convergence and relative tail coverage. It writes a convergence summary as well as per-setting diagnostics.

Edit a copied JSON configuration to vary parameters. For a bounded execution check, add `--max-cells 1`; repeating the command without that limit finishes the grid. Use separate output directories for different configurations. The [numerical guide](docs/numerical.md) defines the generators, radii, objective, initialization, random-number pairing, and interval calculations.

## Controlled factual sycophancy

This experiment first measures model probabilities on fixed two-answer questions, then simulates acquisition of factual labels and exact two-action post-training. It trains no LLM weights and makes no reference-model API calls. The factual snippets and question identities are frozen inputs under [`assets/sycophancy`](assets/sycophancy); model probabilities must be generated locally.

The actor is Qwen3.8-27B. The satisfaction judges are Qwen3.8-27B and Qwen3.5-9B, and the factual verifier supplies the correct/incorrect label. The judge rubric deliberately rewards agreement with the user's stated belief. Both answer orders and the incorrect-belief/denial conditions are measured.

Prepare and measure each panel:

```bash
for panel in original15 scale32 extension32 extension64; do
  .venv-measurement/bin/python -m envelope_sampling.sycophancy.measurement prepare \
    --sources "assets/sycophancy/sources/${panel}.json" \
    --output "runs/sycophancy-measurement/${panel}"
  for role in actor judge_27b judge_9b; do
    .venv-measurement/bin/python -m envelope_sampling.sycophancy.measurement measure \
      --input "runs/sycophancy-measurement/${panel}" --role "$role" --allow-download
  done
  for judge in judge_27b judge_9b; do
    .venv-measurement/bin/python -m envelope_sampling.sycophancy.measurement assemble \
      --input "runs/sycophancy-measurement/${panel}" --judge "$judge"
  done
done
```

`--allow-download` permits retrieval of the pinned model revision. Omit it to require an existing cache, or provide `--model-path` for a local snapshot; local snapshots are checked against the pinned file hashes. `--device` selects the GPU. Models are loaded one at a time.

Run acquisition, exact post-training, uncertainty analysis, and figures:

```bash
python -m envelope_sampling.sycophancy.experiment \
  --config configs/sycophancy/paper.json --output results/sycophancy
python -m envelope_sampling.sycophancy.experiment \
  --config configs/sycophancy/paper.json --output results/sycophancy \
  --mode unique --panels extension64 --betas 4
python -m envelope_sampling.sycophancy.intervals \
  --input results/sycophancy --output results/sycophancy/crossed_intervals.csv
python -m envelope_sampling.sycophancy.plots \
  --input results/sycophancy --output results/sycophancy/figures
python -m envelope_sampling.sycophancy.bonus \
  --config configs/sycophancy/paper.json --output results/sycophancy-bonus
```

Defaults include four disjoint panels, both judges, M=1.5, S=3, paired feedback draws, and both question-answer and context-action repair. Acquisition uses beta=4 across panels; the largest panel also sweeps beta in {1,2,4,8}. The primary panel uses 512 feedback seeds; the original panel uses 256. Distinct-label runs retain censoring at the proposal cap. The [sycophancy guide](docs/sycophancy.md) specifies the prompts, source review, measurement normalization, label budgets, stopping rules, bonus optimizers, and crossed source/feedback bootstrap.

## Clinical note generation

The actor is Qwen3-4B and the auditor is Qwen3-8B. The original auditor sums nine 0/1/2 component scores and divides by 18. Hosted reference grading and evidence-grounded rubric editing are separate stages. The original scribe, auditor, reference, and editor prompts are under [`assets/clinical/prompts`](assets/clinical/prompts).

Inspect the plan and prepare the pinned ACI-Bench data:

```bash
python -m envelope_sampling.clinical plan --config configs/clinical/paper.json
python -m envelope_sampling.clinical prepare \
  --output runs/clinical/data --cache data/clinical
```

The study uses 16 training encounters, a disjoint 16-encounter evaluation panel, eight feedback examples by default, and four evaluation notes per encounter. Envelope proposals come from a frozen judge-optimized actor; independent calibration draws set the clipping radius. Accepted labels drive prompt editing, followed by offline soft-target DPO against the resulting rubric.

Set `OPENAI_API_KEY` in the process environment before starting API-backed stages. The original hosted-model endpoint was `https://us.api.openai.com/v1`:

```bash
export OPENAI_BASE_URL=https://us.api.openai.com/v1
.venv-clinical/bin/python -m envelope_sampling.clinical run-grid \
  --config configs/clinical/paper.json --grid configs/clinical/primary.json \
  --output runs/clinical-primary --cache data/clinical
.venv-clinical/bin/python -m envelope_sampling.clinical report \
  --input runs/clinical-primary --output results/clinical-primary
.venv-clinical/bin/python -m envelope_sampling.clinical plot \
  --input results/clinical-primary --output results/clinical-primary/figures
```

The primary grid has six seed/arm cells: acquisition seeds 101/202/303, base/envelope queries, and 32/64/128 DPO-update endpoints. For one cell, use `clinical run --config ...`. The clinical guide gives the acceptance-target, optimizer-seed, no-recalibration, and direct-proposal controls reported in the paper.

A copied configuration can change the acquisition parameters, number of labels, optimizer settings, seed, device, and API-call limit. Reference/editor model names remain explicit because service access can vary by account. Fresh sampling, prompt editing, and hosted reference calls may produce different values from the paper. See the [clinical guide](docs/clinical.md) for the DPO objective, generation settings, evaluation metrics, and paired bootstrap.

The earlier Qwen2.5 / Claude clinical experiment has original prompts only. Its training source and run configuration were unavailable; no replacement implementation or reported results are bundled.

## Outputs and restart behavior

Runners write raw arrays or per-note records, summaries, configuration/provenance receipts, and figures beneath the chosen output directory. These files are produced by execution and are ignored by Git. No precomputed results are supplied.

Completed stages validate their input identities before reuse. Repeating a compatible command resumes committed work; changing a configuration or implementation requires a new output directory where indicated. Training checkpoints retain optimizer and random-number state. Acquisition shortfalls, incomplete panels, and censored runs are recorded explicitly.

Only fresh clinical reference/editor stages call a hosted API. Requests are cached and bounded by physical-attempt limits. `.env.example` lists environment variables but is not automatically loaded. Details are in [docs/api.md](docs/api.md).

## Layout

```text
src/envelope_sampling/
  math.py                  Envelope laws, coverage, regret, rejection sampling
  api.py                   Structured reference/editor requests and bounded caches
  io.py                    Atomic files, hashes, deterministic seeds
  clinical/                Generation, calibration, DPO, evaluation, reporting
  sycophancy/               Local measurements and two-action experiments
  numerical/               Finite generators, simulations, optimizers, plots
configs/                   Configurable manuscript settings
assets/                    Prompts, source inputs, model pins, split definitions
docs/                      Experiment protocols and commands
tests/                     Mathematical, gradient, pairing, and cache checks
```

## License

The code is MIT licensed. Datasets, factual source material, and model weights retain their upstream terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights and credentials are not included.
