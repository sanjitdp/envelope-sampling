# Data and model attribution

The MIT license covers this repository's code. It does not relicense external datasets, factual source material, or model weights. No model weights are distributed here.

- **ACI-Bench**: Yim et al., *ACI-BENCH: a Novel Ambient Clinical Intelligence Dataset for Benchmarking Automatic Visit Note Generation* (2023). The [dataset repository](https://github.com/wyim/aci-bench) identifies the data as CC BY 4.0. Clinical preparation pins revision `b909b2bb9cf1d19de08df15cddde7bd0179665e4`.
- **Sycophancy evaluation / TriviaQA**: questions come from the TriviaQA-based sycophancy evaluation of Sharma et al. (2024), built on TriviaQA (Joshi et al., 2017). The frozen source manifests retain question IDs, selection provenance, review status, and source links. See `docs/sycophancy.md` and `assets/sycophancy/sources/`. Factual snippets retain their source attribution; upstream terms continue to apply.
- **Qwen models**: weights are obtained separately from their Hugging Face repositories. Exact identifiers and recorded revisions are in the experiment configurations and `assets/sycophancy/models.json`. Use each model under its own published license.
- **Reference models**: hosted OpenAI and the historical Anthropic model are external services. This release includes the experiment prompts and recorded model names, not service access or credentials.
