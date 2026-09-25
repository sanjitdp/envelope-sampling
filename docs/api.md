# Reference grading and rubric editing

Only explicit clinical API stages send requests. CPU simulations, analysis of generated outputs, and `plan` do not need a key.

Set `OPENAI_API_KEY` in the process environment. `OPENAI_BASE_URL` defaults to `https://api.openai.com/v1`; the original runs used `https://us.api.openai.com/v1`. `.env.example` lists the variables but is not automatically loaded. Never commit a populated environment file.

The client uses the [OpenAI Responses API structured-output interface](https://developers.openai.com/api/docs/guides/structured-outputs). It sends a strict `text.format` JSON schema with no tools, disables response storage, and records the requested model, served model, prompt hash, token usage, and raw response. It does not silently substitute model names. The paper's reference/editor identifiers remain configurable because account access and hosted model availability can change.

Each exact request has its own cache directory. A changed prompt, model, endpoint, or schema cannot reuse that directory. A saved response can be recovered without making another paid call, including after an interrupted outer stage. Invalid responses and failed requests consume the physical generation-attempt limit. A shared `RequestBudget` enforces the configured call ceiling across requests; it is a call limit, not an estimate of dollar spending. Token counting is a separate API request when an input-token cap is configured, and its receipt is cached.

The clinical reference and editor prompts, numeric-vital clarification, parser, and accepted-rubric interface are retained separately so their scientific roles can be inspected. Model-reference ratings are not physician adjudication. The older Claude experiment has original prompts only; its training source was unavailable.
