"""AI Reliability Tester.

Run the same prompts against an OpenAI-compatible chat endpoint several
times and measure what developers actually care about before shipping:
does it answer, does it obey format/content checks, how consistent is it,
and how slow is it?  Standard library only -- no dependencies to install.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

__version__ = "0.1.0"

Caller = Callable[[str], dict[str, Any]]

EXAMPLE_SUITE: dict[str, Any] = {
    "name": "example-suite",
    "cases": [
        {
            "id": "capital-city",
            "prompt": "What is the capital of Indonesia? Answer with the city name only.",
            "repeat": 3,
            "contains": ["Jakarta"],
            "max_latency_ms": 10000,
        },
        {
            "id": "json-format",
            "prompt": 'Reply with JSON only: {"answer": "ok", "confidence": 0.95}',
            "repeat": 3,
            "expect_json": True,
            "contains": ["ok"],
        },
        {
            "id": "no-apology",
            "prompt": "Explain what an API is in one short sentence.",
            "repeat": 2,
            "not_contains": ["As an AI"],
            "expect_consistency": False,
        },
    ],
}


class ConfigError(Exception):
    """Raised when a suite file is missing or malformed."""


def load_suite(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"suite file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"suite file is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ConfigError('suite must be a JSON object with a "cases" list')
    if not data["cases"]:
        raise ConfigError("suite has no cases")
    for i, case in enumerate(data["cases"]):
        if not isinstance(case, dict) or not case.get("prompt"):
            raise ConfigError(f'case #{i + 1} is missing a "prompt"')
        repeat = case.get("repeat", 1)
        if not isinstance(repeat, int) or repeat < 1:
            raise ConfigError(f'case #{i + 1}: "repeat" must be a positive integer')
    data.setdefault("name", Path(path).stem)
    return data


def mock_caller(prompt: str) -> dict[str, Any]:
    """Deterministic offline responder, for demos and CI smoke tests."""
    start = time.perf_counter()
    low = prompt.lower()
    if "json" in low:
        text = '{"answer": "ok", "confidence": 0.95}'
    elif "capital of indonesia" in low or "ibu kota indonesia" in low:
        text = "Jakarta"
    else:
        text = f"Mock response to: {prompt.strip()[:80]}"
    return {
        "text": text,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "usage": None,
        "error": None,
    }


def http_caller(
    base_url: str, model: str, api_key: str, temperature: float, timeout: float
) -> Caller:
    url = base_url.rstrip("/") + "/chat/completions"

    def call(prompt: str) -> dict[str, Any]:
        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return {
                "text": "",
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "usage": None,
                "error": str(exc),
            }
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            return {
                "text": "",
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "usage": body.get("usage"),
                "error": "unexpected response shape (no choices[0].message.content)",
            }
        return {
            "text": text,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "usage": body.get("usage"),
            "error": None,
        }

    return call


def check_response(case: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Return a list of failure reasons; empty means the response passed."""
    failures: list[str] = []
    if result.get("error"):
        return [f"request error: {result['error']}"]
    text = result.get("text", "")
    if not text.strip():
        failures.append("empty response")
    for needle in case.get("contains", []):
        if needle.lower() not in text.lower():
            failures.append(f"missing expected text: {needle!r}")
    for needle in case.get("not_contains", []):
        if needle.lower() in text.lower():
            failures.append(f"contains forbidden text: {needle!r}")
    if case.get("regex") and not re.search(case["regex"], text, re.DOTALL):
        failures.append(f"regex did not match: {case['regex']!r}")
    if case.get("expect_json"):
        candidate = text.strip().removeprefix("```json").removeprefix("```")
        candidate = candidate.removesuffix("```").strip()
        try:
            json.loads(candidate)
        except json.JSONDecodeError:
            failures.append("response is not valid JSON")
    max_latency = case.get("max_latency_ms")
    if max_latency is not None and result.get("latency_ms", 0) > max_latency:
        failures.append(
            f"latency {result['latency_ms']:.0f}ms exceeds {max_latency}ms"
        )
    return failures


def consistency(texts: list[str]) -> float:
    """Average pairwise similarity of normalized responses, 0.0-1.0."""
    normalized = [" ".join(t.lower().split()) for t in texts if t.strip()]
    if not normalized:
        return 0.0
    if len(normalized) == 1:
        return 1.0
    ratios = [
        difflib.SequenceMatcher(None, normalized[i], normalized[j]).ratio()
        for i in range(len(normalized))
        for j in range(i + 1, len(normalized))
    ]
    return round(statistics.fmean(ratios), 4)


def grade(score: float) -> str:
    for cutoff, letter in [(90, "A"), (80, "B"), (70, "C"), (60, "D")]:
        if score >= cutoff:
            return letter
    return "F"


def run_suite(suite: dict[str, Any], caller: Caller) -> dict[str, Any]:
    case_reports = []
    for index, case in enumerate(suite["cases"]):
        repeat = case.get("repeat", 1)
        attempts = []
        for _ in range(repeat):
            result = caller(case["prompt"])
            failures = check_response(case, result)
            attempts.append({**result, "failures": failures, "passed": not failures})
        successes = [a for a in attempts if not a.get("error")]
        success_rate = len(successes) / repeat
        pass_rate = sum(1 for a in attempts if a["passed"]) / repeat
        consist = consistency([a["text"] for a in successes])
        if case.get("expect_consistency", True):
            score = 100 * (0.4 * success_rate + 0.4 * pass_rate + 0.2 * consist)
        else:
            score = 100 * (0.5 * success_rate + 0.5 * pass_rate)
        latencies = [a["latency_ms"] for a in attempts]
        case_reports.append(
            {
                "id": case.get("id", f"case-{index + 1}"),
                "prompt": case["prompt"],
                "repeat": repeat,
                "success_rate": round(success_rate, 4),
                "pass_rate": round(pass_rate, 4),
                "consistency": consist,
                "latency_ms_avg": round(statistics.fmean(latencies), 2),
                "latency_ms_max": max(latencies),
                "score": round(score, 2),
                "attempts": attempts,
            }
        )
    overall = round(statistics.fmean(c["score"] for c in case_reports), 2)
    return {
        "suite": suite.get("name", "suite"),
        "tool_version": __version__,
        "overall_score": overall,
        "grade": grade(overall),
        "cases": case_reports,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# AI Reliability Report: {report['suite']}",
        "",
        f"**Overall score: {report['overall_score']}/100 (grade {report['grade']})**",
        "",
        "| Case | Score | Pass | Success | Consistency | Avg latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in report["cases"]:
        lines.append(
            f"| {case['id']} | {case['score']} | {case['pass_rate']:.0%} "
            f"| {case['success_rate']:.0%} | {case['consistency']:.0%} "
            f"| {case['latency_ms_avg']:.0f} ms |"
        )
    failures = [
        (case["id"], failure)
        for case in report["cases"]
        for attempt in case["attempts"]
        for failure in attempt["failures"]
    ]
    lines += ["", "## Failures", ""]
    if failures:
        lines += [f"- `{case_id}`: {failure}" for case_id, failure in failures]
    else:
        lines.append("None. Every attempt passed every check.")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airt",
        description="Test how reliable an AI chat endpoint really is.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="write an example suite file")
    init.add_argument("path", nargs="?", default="suite.json")

    run = sub.add_parser("run", help="run a suite against an endpoint")
    run.add_argument("suite", help="path to the suite JSON file")
    run.add_argument("--mock", action="store_true",
                     help="use the offline mock responder (no API key needed)")
    run.add_argument("--base-url", default="https://api.openai.com/v1",
                     help="OpenAI-compatible base URL (default: %(default)s)")
    run.add_argument("--model", default="gpt-4o-mini")
    run.add_argument("--api-key-env", default="OPENAI_API_KEY",
                     help="env var holding the API key (never put keys in files)")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--timeout", type=float, default=60.0)
    run.add_argument("--min-score", type=float, default=80.0,
                     help="exit 1 below this score, for CI gates")
    run.add_argument("--report", help="also write a Markdown report here")
    run.add_argument("--json", dest="json_path", help="also write JSON results here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        path = Path(args.path)
        if path.exists():
            print(f"refusing to overwrite existing file: {path}", file=sys.stderr)
            return 2
        path.write_text(json.dumps(EXAMPLE_SUITE, indent=2) + "\n", encoding="utf-8")
        print(f"wrote example suite to {path}")
        return 0

    try:
        suite = load_suite(args.suite)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.mock:
        caller: Caller = mock_caller
    else:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            print(
                f"error: ${args.api_key_env} is not set "
                "(or use --mock for an offline demo)",
                file=sys.stderr,
            )
            return 2
        caller = http_caller(
            args.base_url, args.model, api_key, args.temperature, args.timeout
        )

    report = run_suite(suite, caller)
    print(render_markdown(report))
    if args.report:
        Path(args.report).write_text(render_markdown(report), encoding="utf-8")
    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    if report["overall_score"] < args.min_score:
        print(
            f"FAIL: score {report['overall_score']} < min-score {args.min_score}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: score {report['overall_score']} >= min-score {args.min_score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
