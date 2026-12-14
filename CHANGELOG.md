# Changelog

## 0.2.0

Reliability hardening release, driven by the failures developers
actually hit in production LLM endpoints.

### Added
- Lite `json_schema` per case: required keys, types, enums, patterns,
  numeric bounds, `additional_properties: false`, with failure reasons
  naming the offending key.
- Truncation detection: `finish_reason=length` is a named failure.
- HTTP 429/5xx retries with exponential backoff + jitter
  (`--retries`, `--retry-base-delay`); retry counts reported per
  attempt, per case, and per run.
- Latency p50/p95 per case and per run (Markdown table shows p50/p95
  instead of the average).
- Token accounting and estimated cost (`--price-input`,
  `--price-output`, USD per 1M tokens) with a `--max-cost-usd` gate.
- Baseline regression gate: `--baseline report.json` with
  `--max-score-drop`; overall and per-case deltas printed.
- Model comparison: repeat `--model` for a ranking table; the run
  fails if any compared model is below `--min-score`.
- Strict suite validation: unknown keys, duplicate ids, invalid
  regex/schema, and wrong field types are clear config errors.

### Fixed
- Chat content returned as a list of parts is now joined correctly.
- HTTP error bodies are read so provider error messages surface.
- Markdown reports escape pipes/newlines in case ids.
- Mock mode labels the model `mock` unless `--model` is given, and
  estimates token usage (word count) so cost reporting works offline.

## 0.1.0

- First release: repeated prompts against any OpenAI-compatible
  endpoint; success rate, deterministic checks (contains/not-contains,
  regex, JSON validity, latency budget), consistency, one 0-100 score
  with grade, Markdown + JSON reports, CI exit codes, offline mock
  mode, zero dependencies.
