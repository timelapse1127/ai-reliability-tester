# Changelog

## 0.3.1

Bug-fix release from an adversarial audit of the 0.3.0 line; no new
features. (Streaming reliability remains the upcoming 0.4.0.)

### Fixed
- NaN/Inf rejected in suite, baseline, schema bounds, and CLI flags
  -- they silently bypassed every gate (`--min-score nan` passed).
- Invalid UTF-8 bodies and mid-read connection deaths are attempt
  errors, not tracebacks; unreadable suite/baseline/output paths
  and a non-HTTP `--base-url` exit 2 with a clear message.
- Negative usage can no longer make negative cost; float token
  counts are read instead of silently zeroed.
- `finish_reason=content_filter` fails checks; schema enum `[1]`
  no longer accepts `true`; empty `contains`/`not_contains` strings
  and malformed tool `parameters` shapes are config errors;
  duplicate baseline case ids are rejected; provider detail text
  cannot inject Markdown into the report.

## 0.3.0

Tool-call reliability release: agents break when the model calls the
wrong tool, invents one, or emits arguments that do not parse -- all
measurable deterministically, no judge model needed.

### Added
- Suite `tools` (OpenAI function definitions) sent with the request,
  plus `expect_tool`, `tool_args_schema` (the lite schema from 0.2.0
  applied to the expected tool's arguments), and `expect_no_tool`
  for measuring over-triggering on plain-text questions.
- Named tool-call failure taxonomy in every report: `no-call`,
  `wrong-tool`, `hallucinated-tool`, `bad-args`, `over-trigger`,
  `wrong-finish-reason`, with a tool-call pass rate per case and per
  run (Markdown section + JSON fields) feeding the existing score,
  CI gate, and baseline comparison.
- Tolerant tool-call parsing across OpenAI-compatible providers:
  arguments as a JSON string or an object, flat call entries, legacy
  `function_call`, and null content on tool-call responses.
- Offline mock now calls the expected tool with schema-shaped
  arguments (and stays silent for `expect_no_tool`), so
  `examples/tool-suite.json` runs green with no API key.
- Strict validation for the new fields: duplicate tool names,
  `expect_tool` outside the declared tools, contradictory
  `expect_no_tool` + `expect_tool`, and typo'd keys are config errors.

### Changed
- Callers now receive `(prompt, case)`; one-argument callers from
  earlier versions keep working.
- Consistency for tool cases compares the normalized tool calls, not
  the (usually empty) text.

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
