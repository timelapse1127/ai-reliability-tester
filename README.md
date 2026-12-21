# AI Reliability Tester (`airt`)

**Your AI feature worked in the demo. Will it work the 100th time?**

`airt` runs the same prompts against any OpenAI-compatible chat endpoint
repeatedly and scores what developers actually need before shipping:

- **Success rate** — does the endpoint answer at all, every time?
  HTTP 429/5xx are retried with backoff, and the retry count is reported,
  so rate limiting shows up in the report and in latency instead of hiding.
- **Check pass rate** — does the answer obey your rules? Required text,
  forbidden text, regex, valid JSON, a lite JSON schema (required keys,
  types, enums, patterns, numeric bounds), truncation detection
  (`finish_reason=length`), latency budget.
- **Tool-call reliability** — declare tools and the tool you expect;
  every attempt is checked deterministically for the failure modes
  that break agents: no call, wrong tool, hallucinated tool name,
  arguments that don't parse or don't match your schema, and
  over-triggering on questions that needed no tool at all.
- **Streaming reliability** — TTFT p50/p95/p99 (p99 flagged when the
  sample is too small to trust), first *visible* output vs first
  token, inter-token latency, completion rate, and a termination
  taxonomy that blames the model only for provider errors and
  stalls — never for your network.
- **Consistency** — ask the same thing 5 times; do you get the same answer,
  or five different personalities?
- **Latency tail** — p50 and p95 per case, not just the average that
  hides the slow calls users actually feel.
- **Token cost** — prompt/completion tokens summed per run, with an
  estimated USD cost and an optional hard budget gate.
- **Regression vs baseline** — compare against a previous report and
  fail CI when the score drops more than you allow. This is how you
  catch a provider silently updating the model under you.

One score (0–100, grade A–F), a Markdown report for humans, JSON for
machines, and an exit code so CI can block a deploy when the model gets
flaky. **Zero dependencies** — Python 3.10+ standard library only.

## Quick start (offline demo, no API key)

```bash
pip install .
airt init suite.json   # or use examples/suite.json from a repo checkout
airt run suite.json --mock
```

```text
# AI Reliability Report: example-suite (mock)

**Overall score: 100.0/100 (grade A)**

Tokens: 183 (prompt 135, completion 48) · Estimated cost: $0.000000 · Retries: 0

| Case | Score | Pass | Success | Consistency | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| capital-city | 100.0 | 100% | 100% | 100% | 0 ms | 0 ms |
...
PASS: mock=100.0 >= min-score 80.0
```

## Test a real endpoint

The API key is read from an environment variable — never put keys in files.

```bash
export OPENAI_API_KEY="..."
airt run suite.json --model gpt-4o-mini --report report.md --json report.json
```

Any OpenAI-compatible provider works via `--base-url`:

```bash
airt run suite.json \
  --base-url https://your-provider.example/v1 \
  --model your-model \
  --api-key-env YOUR_PROVIDER_API_KEY \
  --temperature 0.7 \
  --min-score 85
```

Exit codes: `0` score ≥ `--min-score`, `1` below it (CI gate), `2` config error.

## Write a suite

`airt init suite.json` creates a starter file:

```json
{
  "name": "my-suite",
  "cases": [
    {
      "id": "json-format",
      "prompt": "Reply with JSON only: {\"answer\": \"ok\"}",
      "repeat": 5,
      "expect_json": true,
      "contains": ["ok"],
      "not_contains": ["As an AI"],
      "regex": "\\{.*\\}",
      "max_latency_ms": 10000,
      "expect_consistency": true,
      "json_schema": {
        "required": ["answer", "confidence"],
        "properties": {
          "answer": {"type": "string", "enum": ["ok"]},
          "confidence": {"type": "number", "minimum": 0, "maximum": 1}
        },
        "additional_properties": false
      }
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `id` | Case name shown in the report |
| `prompt` | The prompt sent on every attempt |
| `repeat` | How many times to ask (default 1; use ≥3 for consistency) |
| `contains` / `not_contains` | Case-insensitive text checks |
| `regex` | Pattern the answer must match |
| `expect_json` | Answer must parse as JSON (code fences are tolerated) |
| `max_latency_ms` | Per-attempt latency budget |
| `expect_consistency` | Set `false` for creative prompts where variety is fine |
| `json_schema` | Lite schema for JSON answers: `required` keys, per-key `type` (`string`/`number`/`integer`/`boolean`/`object`/`array`), `enum`, `pattern`, `minimum`/`maximum`, and `additional_properties: false` to reject surprise keys. Implies the JSON check. |
| `tools` | OpenAI-style function definitions sent with the request |
| `expect_tool` | The tool the model must call (must be one of `tools`) |
| `tool_args_schema` | Lite schema (same shape as `json_schema`) for the expected tool's arguments |
| `expect_no_tool` | `true` when the right answer is plain text; measures over-triggering |
| `stream` | `true` to use SSE streaming and measure TTFT/completion |
| `max_ttft_ms` | Budget for first visible output (requires `stream`) |
| `stall_timeout_ms` | No-bytes gap that counts as a stalled stream (default 10000) |

Suite files are validated strictly: unknown keys (typos), duplicate case
ids, invalid regexes, and wrong field types are config errors with a
message naming the problem — never a traceback, never silently ignored.

## Tool-call reliability

Agents fail one broken tool call at a time, and every failure mode is
checkable without a judge model. Declare the tools, name the one you
expect, and pin its arguments with the same lite schema:

```json
{
  "id": "weather-tool",
  "prompt": "What is the weather in Jakarta tomorrow?",
  "repeat": 5,
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get the weather forecast for a city.",
      "parameters": {"type": "object",
                     "properties": {"city": {"type": "string"}},
                     "required": ["city"]}
    }
  }],
  "expect_tool": "get_weather",
  "tool_args_schema": {
    "required": ["city"],
    "properties": {"city": {"type": "string", "enum": ["Jakarta"]}}
  }
}
```

Each attempt is classified with a named taxonomy — `no-call`,
`wrong-tool`, `hallucinated-tool`, `bad-args` (unparseable JSON or a
schema violation, naming the offending key), `over-trigger` (a tool
call where `expect_no_tool` wanted plain text), and
`wrong-finish-reason` — and the report adds a tool-call pass rate per
case and per run. It feeds the same score, CI gate, and baseline
comparison as every other check, so a provider update that quietly
degrades tool calling fails your build. Provider shape differences
are tolerated: arguments as a JSON string or an object, legacy
`function_call`, null content on tool responses.

Try it offline: `airt run examples/tool-suite.json --mock` (the mock
calls the expected tool with schema-shaped arguments).

## Streaming reliability

Set `"stream": true` on a case and `airt` consumes the SSE stream,
measuring what users actually feel:

```json
{
  "id": "streaming-capital",
  "prompt": "What is the capital of Indonesia?",
  "repeat": 5,
  "contains": ["Jakarta"],
  "stream": true,
  "max_ttft_ms": 5000,
  "stall_timeout_ms": 10000
}
```

Per case and per run you get TTFT p50/p95/p99 (p99 is flagged
unreliable below 20 samples — with a handful of repeats it is
noise), first-visible-output p50/p95 (reasoning tokens and leading
whitespace are not "visible"), inter-token latency average and
minimum (measured between content chunks — providers may batch
several tokens per chunk, so treat it as inter-chunk latency),
stream completion rate, and partial-response counts.

Every stream that does not finish cleanly is classified, because
*why* it died decides whose fault it is:

| Termination | Meaning | Counts against the model? |
| --- | --- | --- |
| `complete` | `[DONE]` or a finish reason arrived | — |
| `provider` | Error chunk, or stream ended with neither (unexpected termination) | yes |
| `stalled` | No bytes for `stall_timeout_ms` | yes |
| `network` | Connection died mid-stream | no |
| `timeout` | Your overall `--timeout` budget ran out | no |
| `app` | Body was not parseable SSE | no |

The provider/network line is drawn at how the connection ended:
a clean close with neither `[DONE]` nor a finish reason is the
provider ending the stream early (`provider`); a connection that
dies abruptly mid-stream (reset, incomplete read) is `network`.
An HTTP error before streaming starts is `provider` for 429/5xx
and `app` for other 4xx (auth, unknown model, bad request — your
configuration, not the model).

Network/timeout/app terminations still lower the completion rate
and appear in the report. Those attempts are excluded from the
success/pass denominators rather than counted as successes — and
if every attempt of a case is cut that way, the case scores 0:
no evidence the model works is not a perfect score. Baseline comparison tracks TTFT p95 and completion deltas,
and a completion drop over 10 points fails the regression gate —
that is how a provider silently degrading streaming gets caught.

Try it offline: `airt run examples/stream-suite.json --mock` (the
mock emits deterministic synthetic stream timings).

## Gates: cost, baseline, model comparison

Token cost creep is silent until the bill arrives. Price the run and cap it:

```bash
airt run suite.json --model gpt-4o-mini \
  --price-input 0.15 --price-output 0.60 \
  --max-cost-usd 0.50
```

Prices are USD per 1M tokens; the report shows total tokens and the
estimated cost, and the run exits `1` if the estimate exceeds the cap.
(Mock mode estimates tokens by word count so this works offline too.)

Catch silent regressions by comparing against a saved report:

```bash
airt run suite.json --model gpt-4o-mini --json baseline.json   # once, known-good
airt run suite.json --model gpt-4o-mini \
  --baseline baseline.json --max-score-drop 5                  # in CI
```

The delta (overall and per case) is printed; a drop beyond the allowance
exits `1`.

Compare models on the same suite by repeating `--model`:

```bash
airt run suite.json --model model-a --model model-b \
  --price-input 0.15 --price-output 0.60
```

You get a ranking table (score, grade, p95, tokens, estimated cost,
retries) plus the full per-model reports. The gate is honest: if *any*
compared model falls below `--min-score`, the run exits `1`.

Retries: `--retries` (default 2) and `--retry-base-delay` (default
0.5s, doubled with jitter) control HTTP 429/5xx handling. Retried calls
count toward latency, and the retry total is in every report.

## Scoring

Per case: `40% success + 40% checks passed + 20% consistency`
(with `expect_consistency: false` it is `50% success + 50% checks`).
Overall score is the mean of case scores. Grades: A ≥ 90, B ≥ 80,
C ≥ 70, D ≥ 60, F below that.

## Why this exists

LLM endpoints fail in ways normal APIs don't: format drift (a code fence
appears, a key disappears), answers truncated at `max_tokens`, rate
limits in bursts, a provider quietly updating the model until your JSON
parser breaks, latency tails far from the average, token costs creeping
up unnoticed — and, for agents, tool calls that name tools that don't
exist or carry arguments that don't parse. A single manual test proves
almost nothing. `airt` turns "it worked when I tried it" into a number
you can gate a release on.

## How it differs from Promptfoo and DeepEval

Promptfoo and DeepEval are good, large evaluation frameworks. `airt`
deliberately is not one:

| | `airt` | Promptfoo | DeepEval |
| --- | --- | --- | --- |
| Focus | Reliability: will it answer, obey format, stay consistent, stay fast and cheap | Prompt/model evaluation + red teaming, dozens of assertion types | Quality metrics, mostly LLM-as-judge |
| Dependencies | None — Python standard library only | Node.js + npm tree | Python + pytest + provider SDKs |
| Judge token cost | Zero: every check is deterministic | Deterministic assertions free; model-graded ones cost tokens | Most metrics call a judge model, so every metric costs tokens |
| Account / telemetry | None; runs fully offline in mock mode | Optional cloud features | Optional cloud platform |
| Output | One score + CI exit code | Rich reports and UI | Pytest-style results |
| Endpoint | Any OpenAI-compatible API, including local servers | Many providers | Many providers |

**When not to use `airt`:** if you need semantic quality judging
("is this summary good?"), RAG faithfulness metrics, red teaming, or a
web UI for exploring results, use Promptfoo or DeepEval — `airt` will
not tell you whether an answer is *wise*, only whether the endpoint
behaves reliably enough to ship. The two approaches compose well:
reliability gate in CI with `airt`, deeper quality evals where they
earn their token cost.

## Roadmap

Part of a small family of practical developer tools:

- [x] **AI reliability tester** — this repo
- [ ] Dependency security scanner
- [ ] API regression tester
- [ ] GitHub issue triage bot
- [ ] AI pull request reviewer

## Development

```bash
python -m unittest discover -s tests -v
```

## License

MIT
