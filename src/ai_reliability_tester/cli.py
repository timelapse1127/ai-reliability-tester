"""AI Reliability Tester.

Run the same prompts against an OpenAI-compatible chat endpoint several
times and measure what developers actually care about before shipping:
does it answer, does it obey format/content checks, does it call the
right tools with valid arguments, how consistent is it, how slow is
the tail (p50/p95), what does it cost, and did it regress versus a
baseline?  Standard library only -- no dependencies to install.
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

__version__ = "0.3.0"

# A caller receives (prompt, case); one-argument callers (prompt only)
# from earlier versions are still accepted by run_suite.
Caller = Callable[..., dict[str, Any]]

WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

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
            "json_schema": {
                "required": ["answer", "confidence"],
                "properties": {
                    "answer": {"type": "string", "enum": ["ok"]},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "additional_properties": False,
            },
        },
        {
            "id": "weather-tool",
            "prompt": "What is the weather in Jakarta tomorrow?",
            "repeat": 3,
            "tools": [WEATHER_TOOL],
            "expect_tool": "get_weather",
            "tool_args_schema": {
                "required": ["city"],
                "properties": {
                    "city": {"type": "string", "enum": ["Jakarta"]},
                },
            },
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
    """Raised when a suite or baseline file is missing or malformed."""


CASE_KEYS = {
    "id", "prompt", "repeat", "contains", "not_contains", "regex",
    "expect_json", "expect_consistency", "max_latency_ms", "json_schema",
    "tools", "expect_tool", "tool_args_schema", "expect_no_tool",
}
TOOL_KEYS = {"type", "function"}
FUNCTION_KEYS = {"name", "description", "parameters", "strict"}
# Failure taxonomy for tool calls; the prefix of each failure reason
# names its category so reports can count them.
TOOL_FAILURE_CATEGORIES = (
    "no-call", "wrong-tool", "hallucinated-tool", "bad-args",
    "over-trigger", "wrong-finish-reason",
)
SCHEMA_KEYS = {"required", "properties", "additional_properties"}
PROPERTY_KEYS = {"type", "enum", "pattern", "minimum", "maximum"}
SCHEMA_TYPES = {"string", "number", "integer", "boolean", "object", "array"}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_schema(schema: Any, where: str, label: str = "json_schema") -> None:
    if not isinstance(schema, dict):
        raise ConfigError(f'{where}: "{label}" must be an object')
    unknown = set(schema) - SCHEMA_KEYS
    if unknown:
        raise ConfigError(f"{where}: unknown {label} key(s): {sorted(unknown)}")
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(
        isinstance(k, str) and k for k in required
    ):
        raise ConfigError(f'{where}: {label} "required" must be a list of strings')
    if "additional_properties" in schema and not isinstance(
        schema["additional_properties"], bool
    ):
        raise ConfigError(f'{where}: "additional_properties" must be true or false')
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ConfigError(f'{where}: {label} "properties" must be an object')
    for key, spec in properties.items():
        _validate_property(key, spec, where, label)


def _validate_property(key: str, spec: Any, where: str, label: str = "json_schema") -> None:
    if not isinstance(spec, dict):
        raise ConfigError(f'{where}: {label} property "{key}" must be an object')
    unknown = set(spec) - PROPERTY_KEYS
    if unknown:
        raise ConfigError(
            f'{where}: unknown key(s) {sorted(unknown)} in {label} property "{key}"'
        )
    if "type" in spec and spec["type"] not in SCHEMA_TYPES:
        raise ConfigError(
            f'{where}: {label} property "{key}" has unknown type {spec["type"]!r}'
        )
    if "enum" in spec and (not isinstance(spec["enum"], list) or not spec["enum"]):
        raise ConfigError(f'{where}: {label} property "{key}" enum must be a non-empty list')
    if "pattern" in spec:
        if not isinstance(spec["pattern"], str):
            raise ConfigError(f'{where}: {label} property "{key}" pattern must be a string')
        try:
            re.compile(spec["pattern"])
        except re.error as exc:
            raise ConfigError(
                f'{where}: {label} property "{key}" pattern is invalid: {exc}'
            ) from exc
    for bound in ("minimum", "maximum"):
        if bound in spec and not _is_number(spec[bound]):
            raise ConfigError(f'{where}: {label} property "{key}" {bound} must be a number')
    if (
        "minimum" in spec and "maximum" in spec
        and spec["minimum"] > spec["maximum"]
    ):
        raise ConfigError(f'{where}: {label} property "{key}" minimum exceeds maximum')


def declared_tool_names(case: dict[str, Any]) -> list[str]:
    """Names of the tools a case declares, in declaration order."""
    names = []
    for tool in case.get("tools") or []:
        if isinstance(tool, dict):
            function = tool.get("function")
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                names.append(function["name"])
    return names


def _validate_tools(case: dict[str, Any], where: str) -> None:
    tools = case.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or not tools:
            raise ConfigError(f'{where}: "tools" must be a non-empty list')
        seen: set[str] = set()
        for tool in tools:
            if not isinstance(tool, dict):
                raise ConfigError(f'{where}: each entry in "tools" must be an object')
            unknown = set(tool) - TOOL_KEYS
            if unknown:
                raise ConfigError(
                    f"{where}: unknown key(s) {sorted(unknown)} in a tool (typo?)"
                )
            if tool.get("type", "function") != "function":
                raise ConfigError(
                    f'{where}: tool "type" must be "function", got {tool.get("type")!r}'
                )
            function = tool.get("function")
            if not isinstance(function, dict):
                raise ConfigError(f'{where}: each tool needs a "function" object')
            unknown = set(function) - FUNCTION_KEYS
            if unknown:
                raise ConfigError(
                    f"{where}: unknown key(s) {sorted(unknown)} in a tool function (typo?)"
                )
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ConfigError(f'{where}: tool function "name" must be a non-empty string')
            if name in seen:
                raise ConfigError(f'{where}: duplicate tool name "{name}"')
            seen.add(name)
            if "description" in function and not isinstance(function["description"], str):
                raise ConfigError(f'{where}: tool "{name}" description must be a string')
            if "parameters" in function and not isinstance(function["parameters"], dict):
                raise ConfigError(f'{where}: tool "{name}" parameters must be an object')
            if "strict" in function and not isinstance(function["strict"], bool):
                raise ConfigError(f'{where}: tool "{name}" strict must be true or false')
    names = declared_tool_names(case)
    expect_tool = case.get("expect_tool")
    if expect_tool is not None:
        if not isinstance(expect_tool, str) or not expect_tool.strip():
            raise ConfigError(f'{where}: "expect_tool" must be a non-empty string')
        if not names:
            raise ConfigError(f'{where}: "expect_tool" requires "tools" to be declared')
        if expect_tool not in names:
            raise ConfigError(
                f'{where}: "expect_tool" {expect_tool!r} is not one of the '
                f"declared tools {names}"
            )
    expect_no_tool = case.get("expect_no_tool")
    if expect_no_tool is not None:
        if not isinstance(expect_no_tool, bool):
            raise ConfigError(f'{where}: "expect_no_tool" must be true or false')
        if expect_no_tool and not names:
            raise ConfigError(
                f'{where}: "expect_no_tool" requires "tools" to be declared '
                "(otherwise there is nothing to over-trigger)"
            )
        if expect_no_tool and expect_tool is not None:
            raise ConfigError(
                f'{where}: "expect_no_tool" and "expect_tool" contradict each other'
            )
    if "tool_args_schema" in case:
        if expect_tool is None:
            raise ConfigError(
                f'{where}: "tool_args_schema" requires "expect_tool" '
                "(it validates that tool's arguments)"
            )
        _validate_schema(case["tool_args_schema"], where, label="tool_args_schema")


def _validate_case(case: Any, index: int, seen_ids: set[str]) -> None:
    where = f"case #{index + 1}"
    if not isinstance(case, dict):
        raise ConfigError(f"{where} must be an object")
    unknown = set(case) - CASE_KEYS
    if unknown:
        raise ConfigError(f"{where}: unknown key(s): {sorted(unknown)} (typo?)")
    case_id = case.get("id", f"case-{index + 1}")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ConfigError(f'{where}: "id" must be a non-empty string')
    if case_id in seen_ids:
        raise ConfigError(f'{where}: duplicate case id "{case_id}"')
    seen_ids.add(case_id)
    where = f'case "{case_id}"'
    prompt = case.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ConfigError(f'{where}: "prompt" must be a non-empty string')
    repeat = case.get("repeat", 1)
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ConfigError(f'{where}: "repeat" must be a positive integer')
    for field in ("contains", "not_contains"):
        value = case.get(field, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f'{where}: "{field}" must be a list of strings')
    if "regex" in case:
        if not isinstance(case["regex"], str):
            raise ConfigError(f'{where}: "regex" must be a string')
        try:
            re.compile(case["regex"])
        except re.error as exc:
            raise ConfigError(f'{where}: "regex" is invalid: {exc}') from exc
    for field in ("expect_json", "expect_consistency"):
        if field in case and not isinstance(case[field], bool):
            raise ConfigError(f'{where}: "{field}" must be true or false')
    if "max_latency_ms" in case:
        value = case["max_latency_ms"]
        if not _is_number(value) or value < 0:
            raise ConfigError(f'{where}: "max_latency_ms" must be a non-negative number')
    if "json_schema" in case:
        _validate_schema(case["json_schema"], where)
    _validate_tools(case, where)


def load_suite(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"suite file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"suite file is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ConfigError('suite must be a JSON object with a "cases" list')
    unknown = set(data) - {"name", "cases"}
    if unknown:
        raise ConfigError(f"suite: unknown key(s): {sorted(unknown)} (typo?)")
    if "name" in data and not isinstance(data["name"], str):
        raise ConfigError('suite: "name" must be a string')
    if not data["cases"]:
        raise ConfigError("suite has no cases")
    seen_ids: set[str] = set()
    for i, case in enumerate(data["cases"]):
        _validate_case(case, i, seen_ids)
    data.setdefault("name", Path(path).stem)
    return data


def _mock_tool_arguments(function: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Plausible deterministic arguments from a tool's parameter schema."""
    parameters = function.get("parameters") or {}
    properties = parameters.get("properties") or {}
    required = parameters.get("required") or []
    arguments: dict[str, Any] = {}
    for key, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        if "enum" in spec and spec["enum"]:
            arguments[key] = spec["enum"][0]
        elif key in required:
            kind = spec.get("type", "string")
            if kind == "string":
                arguments[key] = "Jakarta" if "jakarta" in prompt.lower() else "example"
            elif kind in ("number", "integer"):
                arguments[key] = 1
            elif kind == "boolean":
                arguments[key] = True
            elif kind == "array":
                arguments[key] = []
            elif kind == "object":
                arguments[key] = {}
    for key in required:
        arguments.setdefault(key, "example")
    return arguments


def mock_caller(
    prompt: str, case: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Deterministic offline responder, for demos and CI smoke tests.

    Token usage is a rough word-count estimate so cost reporting can be
    exercised offline; it is not a real tokenizer.  When the case
    declares tools, the mock calls the expected tool (or the first
    declared one) with schema-shaped arguments, unless the case
    expects no tool call.
    """
    start = time.perf_counter()
    low = prompt.lower()
    tool_calls: list[dict[str, Any]] = []
    finish_reason = None
    tools = (case or {}).get("tools") or []
    if tools and not (case or {}).get("expect_no_tool"):
        expected = (case or {}).get("expect_tool")
        chosen = next(
            (t for t in tools if t["function"]["name"] == expected), tools[0]
        )
        function = chosen["function"]
        arguments = _mock_tool_arguments(function, prompt)
        # The expected-args schema may pin values (e.g. an enum city);
        # honor it so the offline demo passes its own checks.
        schema = (case or {}).get("tool_args_schema") or {}
        for key, spec in (schema.get("properties") or {}).items():
            if isinstance(spec, dict) and spec.get("enum"):
                arguments[key] = spec["enum"][0]
        tool_calls = [{
            "name": function["name"],
            "arguments": json.dumps(arguments),
        }]
        text = ""
        finish_reason = "tool_calls"
    elif "json" in low:
        text = '{"answer": "ok", "confidence": 0.95}'
    elif "capital of indonesia" in low or "ibu kota indonesia" in low:
        text = "Jakarta"
    else:
        text = f"Mock response to: {prompt.strip()[:80]}"
    prompt_tokens = len(prompt.split())
    completion_tokens = len(text.split()) + sum(
        len(str(call["arguments"]).split()) for call in tool_calls
    )
    return {
        "text": text,
        "tool_calls": tool_calls,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "error": None,
        "finish_reason": finish_reason,
        "retries": 0,
    }


def _extract_text(content: Any) -> str:
    """Chat content may be a string or a list of parts; join text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except Exception:
        raw = ""
    message = raw.strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                message = str(err["message"])
            elif isinstance(err, str):
                message = err
    except json.JSONDecodeError:
        pass
    suffix = f": {message[:200]}" if message else ""
    return f"HTTP {exc.code}{suffix}"


def http_caller(
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    timeout: float,
    retries: int = 2,
    retry_base_delay: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Caller:
    """Caller for an OpenAI-compatible endpoint.

    HTTP 429 and 5xx are retried with exponential backoff plus jitter;
    the retry count is reported per attempt so rate limiting is visible
    in the score instead of silently absorbed.  ``sleep`` and ``opener``
    are injectable for tests.
    """
    url = base_url.rstrip("/") + "/chat/completions"

    def call(
        prompt: str, case: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        body_payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        tools = (case or {}).get("tools")
        if tools:
            body_payload["tools"] = tools
        payload = json.dumps(body_payload).encode("utf-8")
        start = time.perf_counter()
        attempt = 0
        while True:
            request = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            try:
                with opener(request, timeout=timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if retryable and attempt < retries:
                    delay = retry_base_delay * (2**attempt)
                    delay += random.uniform(0, retry_base_delay * 0.25)
                    sleep(delay)
                    attempt += 1
                    continue
                return _error_result(start, _http_error_message(exc), attempt)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                return _error_result(start, str(exc), attempt)
        return _success_result(start, body, attempt)

    return call


def _error_result(start: float, message: str, retries: int) -> dict[str, Any]:
    return {
        "text": "",
        "tool_calls": [],
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "usage": None,
        "error": message,
        "finish_reason": None,
        "retries": retries,
    }


def _extract_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize tool calls across OpenAI-compatible provider shapes.

    Handles ``message.tool_calls`` (arguments as a JSON string or,
    from some providers, already an object), flat ``{name, arguments}``
    entries, and the legacy ``message.function_call``.  Malformed
    entries keep their raw shape under a ``None`` name so the checker
    can report them instead of crashing.
    """
    calls: list[dict[str, Any]] = []
    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list):
        for entry in raw_calls:
            if not isinstance(entry, dict):
                calls.append({"name": None, "arguments": None})
                continue
            function = entry.get("function")
            if isinstance(function, dict):
                calls.append({
                    "name": function.get("name"),
                    "arguments": function.get("arguments"),
                })
            else:
                calls.append({
                    "name": entry.get("name"),
                    "arguments": entry.get("arguments"),
                })
    legacy = message.get("function_call")
    if isinstance(legacy, dict):
        calls.append({
            "name": legacy.get("name"),
            "arguments": legacy.get("arguments"),
        })
    return calls


def _success_result(start: float, body: Any, retries: int) -> dict[str, Any]:
    latency = round((time.perf_counter() - start) * 1000, 2)
    if not isinstance(body, dict):
        return _error_result(start, "unexpected response shape (not an object)", retries)
    try:
        choice = body["choices"][0]
        message = choice["message"]
        if not isinstance(message, dict):
            raise TypeError("message is not an object")
        # Tool-call responses often carry null content; that is fine.
        text = _extract_text(message.get("content"))
        tool_calls = _extract_tool_calls(message)
    except (KeyError, IndexError, TypeError):
        return {
            "text": "",
            "tool_calls": [],
            "latency_ms": latency,
            "usage": body.get("usage"),
            "error": "unexpected response shape (no choices[0].message)",
            "finish_reason": None,
            "retries": retries,
        }
    return {
        "text": text,
        "tool_calls": tool_calls,
        "latency_ms": latency,
        "usage": body.get("usage"),
        "error": None,
        "finish_reason": choice.get("finish_reason"),
        "retries": retries,
    }


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return "null"


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "number":
        return _is_number(value)
    return _type_name(value) == expected


def validate_json_schema(data: Any, schema: dict[str, Any]) -> list[str]:
    """Lite JSON-schema check; failure reasons name the offending key."""
    if not isinstance(data, dict):
        return [f"JSON schema: expected object, got {_type_name(data)}"]
    failures: list[str] = []
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in data:
            failures.append(f"JSON schema: missing required key '{key}'")
    if schema.get("additional_properties") is False:
        for key in data:
            if key not in properties:
                failures.append(f"JSON schema: unexpected key '{key}'")
    for key, spec in properties.items():
        if key not in data:
            continue
        value = data[key]
        if "type" in spec and not _type_matches(value, spec["type"]):
            failures.append(
                f"JSON schema: key '{key}' expected {spec['type']}, "
                f"got {_type_name(value)}"
            )
            continue
        if "enum" in spec and value not in spec["enum"]:
            failures.append(f"JSON schema: key '{key}' value {value!r} not in enum {spec['enum']!r}")
        if "pattern" in spec and isinstance(value, str):
            if not re.search(spec["pattern"], value):
                failures.append(f"JSON schema: key '{key}' does not match pattern {spec['pattern']!r}")
        if _is_number(value):
            if "minimum" in spec and value < spec["minimum"]:
                failures.append(f"JSON schema: key '{key}' value {value} below minimum {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                failures.append(f"JSON schema: key '{key}' value {value} above maximum {spec['maximum']}")
    return failures


def _parse_json_answer(text: str) -> Any:
    candidate = text.strip()
    for fence in ("```json", "```JSON", "```"):
        if candidate.startswith(fence):
            candidate = candidate[len(fence):]
            break
    candidate = candidate.removesuffix("```").strip()
    return json.loads(candidate)


def _parse_tool_arguments(call: dict[str, Any]) -> tuple[Any, str | None]:
    """Return (arguments, error). Arguments may be a dict, a JSON
    string, or empty (treated as {}); anything else is bad-args."""
    arguments = call.get("arguments")
    if arguments is None or arguments == "":
        return {}, None
    if isinstance(arguments, dict):
        return arguments, None
    if isinstance(arguments, str):
        try:
            return json.loads(arguments), None
        except json.JSONDecodeError as exc:
            return None, f"arguments are not valid JSON ({exc.msg})"
    return None, f"arguments have unexpected type {_type_name(arguments)}"


def check_tool_calls(
    case: dict[str, Any], result: dict[str, Any]
) -> list[str]:
    """Deterministic tool-call checks with a named failure taxonomy.

    Categories: no-call, wrong-tool, hallucinated-tool, bad-args,
    over-trigger, wrong-finish-reason.  Runs whenever the case
    declares tools; hallucinated names and unparseable arguments are
    flagged even without an expected tool.
    """
    declared = declared_tool_names(case)
    if not declared:
        return []
    calls = result.get("tool_calls") or []
    failures: list[str] = []
    names = [call.get("name") for call in calls]
    for name in names:
        if name not in declared:
            failures.append(
                f"tool-call hallucinated-tool: {name!r} is not one of the "
                f"declared tools {declared}"
            )
    if case.get("expect_no_tool"):
        if calls:
            failures.append(
                "tool-call over-trigger: expected a plain text answer, "
                f"but the model called {names}"
            )
        return failures
    expected = case.get("expect_tool")
    if expected is not None:
        if not calls:
            failures.append(
                f"tool-call no-call: expected tool {expected!r} "
                "but the model called no tool"
            )
        elif expected not in names:
            wrong = [n for n in names if n in declared]
            if wrong:
                failures.append(
                    f"tool-call wrong-tool: expected {expected!r}, "
                    f"model called {wrong}"
                )
        finish = result.get("finish_reason")
        if calls and finish is not None and finish != "tool_calls":
            failures.append(
                "tool-call wrong-finish-reason: expected "
                f"'tool_calls', got {finish!r}"
            )
    schema = case.get("tool_args_schema")
    for call in calls:
        arguments, error = _parse_tool_arguments(call)
        if error is not None:
            failures.append(
                f"tool-call bad-args: {call.get('name')!r} {error}"
            )
            continue
        if schema is not None and call.get("name") == expected:
            for failure in validate_json_schema(arguments, schema):
                failures.append(
                    "tool-call bad-args: "
                    + failure.removeprefix("JSON schema: ")
                )
    return failures


def tool_failure_category(failure: str) -> str | None:
    for category in TOOL_FAILURE_CATEGORIES:
        if failure.startswith(f"tool-call {category}:"):
            return category
    return None


def check_response(case: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Return a list of failure reasons; empty means the response passed."""
    failures: list[str] = []
    if result.get("error"):
        return [f"request error: {result['error']}"]
    if result.get("finish_reason") == "length":
        failures.append(
            "response truncated (finish_reason=length, hit max_tokens)"
        )
    text = result.get("text", "")
    if not text.strip() and not result.get("tool_calls"):
        failures.append("empty response")
    failures.extend(check_tool_calls(case, result))
    for needle in case.get("contains", []):
        if needle.lower() not in text.lower():
            failures.append(f"missing expected text: {needle!r}")
    for needle in case.get("not_contains", []):
        if needle.lower() in text.lower():
            failures.append(f"contains forbidden text: {needle!r}")
    if case.get("regex") and not re.search(case["regex"], text, re.DOTALL):
        failures.append(f"regex did not match: {case['regex']!r}")
    if case.get("expect_json") or "json_schema" in case:
        try:
            parsed = _parse_json_answer(text)
        except json.JSONDecodeError:
            failures.append("response is not valid JSON")
        else:
            if "json_schema" in case:
                failures.extend(validate_json_schema(parsed, case["json_schema"]))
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


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (pct in 0-100); 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (pct / 100) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * fraction, 2)


def grade(score: float) -> str:
    for cutoff, letter in [(90, "A"), (80, "B"), (70, "C"), (60, "D")]:
        if score >= cutoff:
            return letter
    return "F"


def _usage_tokens(attempt: dict[str, Any]) -> tuple[int, int]:
    usage = attempt.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    prompt = prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else 0
    completion = (
        completion if isinstance(completion, int) and not isinstance(completion, bool) else 0
    )
    return prompt, completion


def run_suite(
    suite: dict[str, Any],
    caller: Caller,
    model: str | None = None,
    price_input: float = 0.0,
    price_output: float = 0.0,
) -> dict[str, Any]:
    """Run every case; prices are USD per 1M prompt/completion tokens."""
    case_reports = []
    all_latencies: list[float] = []
    total_prompt = total_completion = total_retries = 0
    tool_attempts = tool_passes = 0
    total_tool_failures: dict[str, int] = {}
    # Callers written against v0.2 take only the prompt; newer ones
    # also receive the case (so they can send its tools).
    try:
        caller_takes_case = len(inspect.signature(caller).parameters) >= 2
    except (TypeError, ValueError):
        caller_takes_case = True
    for index, case in enumerate(suite["cases"]):
        repeat = case.get("repeat", 1)
        attempts = []
        for _ in range(repeat):
            if caller_takes_case:
                result = dict(caller(case["prompt"], case))
            else:
                result = dict(caller(case["prompt"]))
            result.setdefault("finish_reason", None)
            result.setdefault("retries", 0)
            result.setdefault("tool_calls", [])
            failures = check_response(case, result)
            attempts.append({**result, "failures": failures, "passed": not failures})
        successes = [a for a in attempts if not a.get("error")]
        success_rate = len(successes) / repeat
        pass_rate = sum(1 for a in attempts if a["passed"]) / repeat
        consist = consistency([
            a["text"] or json.dumps(a.get("tool_calls") or [], sort_keys=True)
            for a in successes
        ])
        is_tool_case = bool(declared_tool_names(case))
        tool_failure_counts: dict[str, int] = {}
        tool_pass_rate = None
        if is_tool_case:
            clean = 0
            for attempt in attempts:
                categories = [
                    tool_failure_category(f) for f in attempt["failures"]
                ]
                categories = [c for c in categories if c]
                if not categories and not attempt.get("error"):
                    clean += 1
                for category in categories:
                    tool_failure_counts[category] = (
                        tool_failure_counts.get(category, 0) + 1
                    )
                    total_tool_failures[category] = (
                        total_tool_failures.get(category, 0) + 1
                    )
            tool_pass_rate = round(clean / repeat, 4)
            tool_attempts += repeat
            tool_passes += clean
        if case.get("expect_consistency", True):
            score = 100 * (0.4 * success_rate + 0.4 * pass_rate + 0.2 * consist)
        else:
            score = 100 * (0.5 * success_rate + 0.5 * pass_rate)
        latencies = [a["latency_ms"] for a in attempts]
        all_latencies.extend(latencies)
        case_prompt = sum(_usage_tokens(a)[0] for a in attempts)
        case_completion = sum(_usage_tokens(a)[1] for a in attempts)
        case_retries = sum(a.get("retries", 0) for a in attempts)
        total_prompt += case_prompt
        total_completion += case_completion
        total_retries += case_retries
        case_reports.append(
            {
                "id": case.get("id", f"case-{index + 1}"),
                "prompt": case["prompt"],
                "repeat": repeat,
                "success_rate": round(success_rate, 4),
                "pass_rate": round(pass_rate, 4),
                "consistency": consist,
                "latency_ms_avg": round(statistics.fmean(latencies), 2),
                "latency_ms_p50": percentile(latencies, 50),
                "latency_ms_p95": percentile(latencies, 95),
                "latency_ms_max": max(latencies),
                "prompt_tokens": case_prompt,
                "completion_tokens": case_completion,
                "retries": case_retries,
                "tool_call_pass_rate": tool_pass_rate,
                "tool_failure_counts": tool_failure_counts,
                "score": round(score, 2),
                "attempts": attempts,
            }
        )
    overall = round(statistics.fmean(c["score"] for c in case_reports), 2)
    cost = (total_prompt / 1_000_000) * price_input + (
        total_completion / 1_000_000
    ) * price_output
    return {
        "suite": suite.get("name", "suite"),
        "tool_version": __version__,
        "model": model,
        "overall_score": overall,
        "grade": grade(overall),
        "latency_ms_p50": percentile(all_latencies, 50),
        "latency_ms_p95": percentile(all_latencies, 95),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "estimated_cost_usd": round(cost, 6),
        "total_retries": total_retries,
        "tool_call_pass_rate": (
            round(tool_passes / tool_attempts, 4) if tool_attempts else None
        ),
        "tool_failure_counts": total_tool_failures,
        "cases": case_reports,
    }


def load_baseline(path: str | Path) -> dict[str, Any]:
    """Load a previous --json report to compare against."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"baseline file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"baseline file is not valid JSON: {exc}") from exc
    if isinstance(data, dict) and isinstance(data.get("models"), list):
        if len(data["models"]) != 1:
            raise ConfigError(
                "baseline report contains multiple models; "
                "use a single-model report as baseline"
            )
        data = data["models"][0]
    if not isinstance(data, dict) or not _is_number(data.get("overall_score")):
        raise ConfigError(
            'baseline must be an airt JSON report with a numeric "overall_score"'
        )
    cases = data.get("cases", [])
    if not isinstance(cases, list) or not all(
        isinstance(c, dict) and isinstance(c.get("id"), str)
        and _is_number(c.get("score"))
        for c in cases
    ):
        raise ConfigError('baseline "cases" must list objects with "id" and numeric "score"')
    return data


def compare_baseline(
    report: dict[str, Any], baseline: dict[str, Any], max_score_drop: float
) -> dict[str, Any]:
    baseline_cases = {c["id"]: c["score"] for c in baseline.get("cases", [])}
    current_cases = {c["id"]: c["score"] for c in report["cases"]}
    case_deltas = []
    for case_id in sorted(set(baseline_cases) | set(current_cases)):
        base = baseline_cases.get(case_id)
        current = current_cases.get(case_id)
        delta = (
            round(current - base, 2)
            if base is not None and current is not None
            else None
        )
        case_deltas.append(
            {"id": case_id, "baseline": base, "current": current, "delta": delta}
        )
    delta = round(report["overall_score"] - baseline["overall_score"], 2)
    return {
        "baseline_score": baseline["overall_score"],
        "current_score": report["overall_score"],
        "delta": delta,
        "max_score_drop": max_score_drop,
        "regressed": delta < -max_score_drop,
        "case_deltas": case_deltas,
    }


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def render_markdown(report: dict[str, Any]) -> str:
    title = report["suite"]
    if report.get("model"):
        title = f"{title} ({report['model']})"
    lines = [
        f"# AI Reliability Report: {_md_cell(title)}",
        "",
        f"**Overall score: {report['overall_score']}/100 (grade {report['grade']})**",
        "",
        f"Tokens: {report.get('total_tokens', 0)} "
        f"(prompt {report.get('prompt_tokens', 0)}, "
        f"completion {report.get('completion_tokens', 0)}) · "
        f"Estimated cost: ${report.get('estimated_cost_usd', 0):.6f} · "
        f"Retries: {report.get('total_retries', 0)}",
        "",
        "| Case | Score | Pass | Success | Consistency | p50 | p95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in report["cases"]:
        lines.append(
            f"| {_md_cell(case['id'])} | {case['score']} | {case['pass_rate']:.0%} "
            f"| {case['success_rate']:.0%} | {case['consistency']:.0%} "
            f"| {case.get('latency_ms_p50', 0):.0f} ms "
            f"| {case.get('latency_ms_p95', 0):.0f} ms |"
        )
    tool_cases = [
        c for c in report["cases"] if c.get("tool_call_pass_rate") is not None
    ]
    if tool_cases:
        overall_rate = report.get("tool_call_pass_rate")
        lines += [
            "",
            f"Tool-call pass rate: {overall_rate:.0%} overall",
            "",
        ]
        for case in tool_cases:
            counts = case.get("tool_failure_counts") or {}
            detail = (
                ", ".join(f"{k} x{v}" for k, v in sorted(counts.items()))
                if counts else "no tool-call failures"
            )
            lines.append(
                f"- `{_md_cell(case['id'])}`: "
                f"{case['tool_call_pass_rate']:.0%} ({detail})"
            )
    baseline = report.get("baseline")
    if baseline:
        lines += [
            "",
            f"Baseline: {baseline['baseline_score']} -> "
            f"{baseline['current_score']} (delta {baseline['delta']:+.2f}, "
            f"allowed drop {baseline['max_score_drop']})",
        ]
        for entry in baseline["case_deltas"]:
            if entry["delta"] is not None and entry["delta"] != 0:
                lines.append(
                    f"- `{_md_cell(entry['id'])}`: {entry['baseline']} -> "
                    f"{entry['current']} ({entry['delta']:+.2f})"
                )
    failures = [
        (case["id"], failure)
        for case in report["cases"]
        for attempt in case["attempts"]
        for failure in attempt["failures"]
    ]
    lines += ["", "## Failures", ""]
    if failures:
        lines += [f"- `{_md_cell(case_id)}`: {failure}" for case_id, failure in failures]
    else:
        lines.append("None. Every attempt passed every check.")
    lines.append("")
    return "\n".join(lines)


def render_compare_markdown(reports: list[dict[str, Any]]) -> str:
    ranked = sorted(reports, key=lambda r: r["overall_score"], reverse=True)
    lines = [
        f"# AI Reliability Comparison: {_md_cell(ranked[0]['suite'])}",
        "",
        "| Rank | Model | Score | Grade | p95 | Tokens | Est. cost | Retries |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, report in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {_md_cell(report.get('model'))} "
            f"| {report['overall_score']} | {report['grade']} "
            f"| {report.get('latency_ms_p95', 0):.0f} ms "
            f"| {report.get('total_tokens', 0)} "
            f"| ${report.get('estimated_cost_usd', 0):.6f} "
            f"| {report.get('total_retries', 0)} |"
        )
    lines.append("")
    for report in reports:
        lines.append(render_markdown(report))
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
    run.add_argument("--model", action="append", default=None,
                     help="model name; repeat to compare models "
                          "(default: gpt-4o-mini)")
    run.add_argument("--api-key-env", default="OPENAI_API_KEY",
                     help="env var holding the API key (never put keys in files)")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--timeout", type=float, default=60.0)
    run.add_argument("--retries", type=int, default=2,
                     help="retries on HTTP 429/5xx (default: %(default)s)")
    run.add_argument("--retry-base-delay", type=float, default=0.5,
                     help="first retry delay in seconds, doubled each retry")
    run.add_argument("--price-input", type=float, default=0.0,
                     help="USD per 1M prompt tokens, for cost estimates")
    run.add_argument("--price-output", type=float, default=0.0,
                     help="USD per 1M completion tokens, for cost estimates")
    run.add_argument("--max-cost-usd", type=float, default=None,
                     help="exit 1 if estimated run cost exceeds this")
    run.add_argument("--baseline", help="previous --json report to compare against")
    run.add_argument("--max-score-drop", type=float, default=5.0,
                     help="allowed overall score drop vs baseline")
    run.add_argument("--min-score", type=float, default=80.0,
                     help="exit 1 below this score, for CI gates")
    run.add_argument("--report", help="also write a Markdown report here")
    run.add_argument("--json", dest="json_path", help="also write JSON results here")
    return parser


def _validate_run_args(args: argparse.Namespace) -> str | None:
    if args.retries < 0:
        return "--retries must be >= 0"
    if args.retry_base_delay < 0:
        return "--retry-base-delay must be >= 0"
    if args.timeout <= 0:
        return "--timeout must be > 0"
    if args.price_input < 0 or args.price_output < 0:
        return "--price-input/--price-output must be >= 0"
    if args.max_cost_usd is not None and args.max_cost_usd < 0:
        return "--max-cost-usd must be >= 0"
    if args.max_score_drop < 0:
        return "--max-score-drop must be >= 0"
    return None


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

    problem = _validate_run_args(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    try:
        suite = load_suite(args.suite)
        baseline = load_baseline(args.baseline) if args.baseline else None
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    models = args.model or (["mock"] if args.mock else ["gpt-4o-mini"])
    api_key = ""
    if not args.mock:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            print(
                f"error: ${args.api_key_env} is not set "
                "(or use --mock for an offline demo)",
                file=sys.stderr,
            )
            return 2

    reports = []
    for model in models:
        caller: Caller = (
            mock_caller
            if args.mock
            else http_caller(
                args.base_url, model, api_key, args.temperature, args.timeout,
                retries=args.retries, retry_base_delay=args.retry_base_delay,
            )
        )
        report = run_suite(
            suite, caller, model=model,
            price_input=args.price_input, price_output=args.price_output,
        )
        if baseline is not None:
            report["baseline"] = compare_baseline(
                report, baseline, args.max_score_drop
            )
        reports.append(report)

    if len(reports) == 1:
        markdown = render_markdown(reports[0])
        payload: dict[str, Any] = reports[0]
    else:
        markdown = render_compare_markdown(reports)
        payload = {
            "suite": suite.get("name", "suite"),
            "tool_version": __version__,
            "models": reports,
        }
    print(markdown)
    if args.report:
        Path(args.report).write_text(markdown, encoding="utf-8")
    if args.json_path:
        Path(args.json_path).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return _gate(reports, args)


def _gate(reports: list[dict[str, Any]], args: argparse.Namespace) -> int:
    failed = False
    for report in reports:
        label = report.get("model") or "model"
        if report["overall_score"] < args.min_score:
            print(
                f"FAIL: {label} score {report['overall_score']} "
                f"< min-score {args.min_score}",
                file=sys.stderr,
            )
            failed = True
        baseline = report.get("baseline")
        if baseline and baseline["regressed"]:
            print(
                f"FAIL: {label} regressed {baseline['delta']:+.2f} vs baseline "
                f"(allowed drop {args.max_score_drop})",
                file=sys.stderr,
            )
            failed = True
    total_cost = round(sum(r["estimated_cost_usd"] for r in reports), 6)
    if args.max_cost_usd is not None and total_cost > args.max_cost_usd:
        print(
            f"FAIL: estimated cost ${total_cost:.6f} "
            f"> max-cost-usd {args.max_cost_usd}",
            file=sys.stderr,
        )
        failed = True
    if failed:
        return 1
    scores = ", ".join(
        f"{r.get('model')}={r['overall_score']}" for r in reports
    )
    print(f"PASS: {scores} >= min-score {args.min_score}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
