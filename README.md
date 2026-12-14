# AI Reliability Tester (`airt`)

**Your AI feature worked in the demo. Will it work the 100th time?**

`airt` runs the same prompts against any OpenAI-compatible chat endpoint
repeatedly and scores what developers actually need before shipping:

- **Success rate** — does the endpoint answer at all, every time?
- **Check pass rate** — does the answer obey your rules? Required text,
  forbidden text, regex, valid JSON, latency budget.
- **Consistency** — ask the same thing 5 times; do you get the same answer,
  or five different personalities?
- **Latency** — average and worst-case, per case.

One score (0–100, grade A–F), a Markdown report for humans, JSON for
machines, and an exit code so CI can block a deploy when the model gets
flaky. **Zero dependencies** — Python 3.10+ standard library only.

## Quick start (offline demo, no API key)

```bash
pip install .
airt run examples/suite.json --mock
```

```text
# AI Reliability Report: example-suite

**Overall score: 100.0/100 (grade A)**

| Case | Score | Pass | Success | Consistency | Avg latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| capital-city | 100.0 | 100% | 100% | 100% | 0 ms |
...
PASS: score 100.0 >= min-score 80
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
      "expect_consistency": true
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

## Scoring

Per case: `40% success + 40% checks passed + 20% consistency`
(consistency excluded when `expect_consistency` is `false`).
Overall score is the mean of case scores. Grades: A ≥ 90, B ≥ 80,
C ≥ 70, D ≥ 60, F below that.

## Why this exists

LLM endpoints fail in ways normal APIs don't: format drift, silent
refusals, answers that change every call, latency spikes. A single manual
test proves almost nothing. `airt` turns "it worked when I tried it" into
a number you can gate a release on.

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
