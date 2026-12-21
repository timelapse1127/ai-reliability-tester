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
import gzip
import http.client
import inspect
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Callable

__version__ = "0.3.1"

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
    "over-trigger", "extra-tool", "wrong-finish-reason",
)
SCHEMA_KEYS = {"required", "properties", "additional_properties"}
PROPERTY_KEYS = {"type", "enum", "pattern", "minimum", "maximum"}
SCHEMA_TYPES = {"string", "number", "integer", "boolean", "object", "array"}


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and (isinstance(value, int) or math.isfinite(value)))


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
    if "type" in spec and not (isinstance(spec["type"], str) and spec["type"] in SCHEMA_TYPES):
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
            if "parameters" in function:
                parameters = function["parameters"]
                if not isinstance(parameters, dict):
                    raise ConfigError(f'{where}: tool "{name}" parameters must be an object')
                properties = parameters.get("properties", {})
                if not isinstance(properties, dict) or not all(
                    isinstance(v, dict)
                    and ("enum" not in v or isinstance(v["enum"], list))
                    for v in properties.values()
                ):
                    raise ConfigError(
                        f'{where}: tool "{name}" parameters.properties must be an object'
                    )
                required = parameters.get("required", [])
                if not isinstance(required, list) or not all(
                    isinstance(k, str) and k for k in required
                ):
                    raise ConfigError(
                        f'{where}: tool "{name}" parameters.required must be a list of strings'
                    )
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
    if repeat > 1000:
        raise ConfigError(
            f'{where}: "repeat" must be <= 1000 (each repeat is a real '
            "request; a typo here hangs CI and bills the endpoint)"
        )
    for field in ("contains", "not_contains"):
        value = case.get(field, [])
        if not isinstance(value, list) or not all(
            isinstance(v, str) and v for v in value
        ):
            raise ConfigError(f'{where}: "{field}" must be a list of non-empty strings')
    if "regex" in case:
        if not isinstance(case["regex"], str) or not case["regex"]:
            raise ConfigError(f'{where}: "regex" must be a non-empty string')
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


def _loads_no_dupes(text: str) -> Any:
    def hook(pairs: list) -> dict:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key!r}")
            obj[key] = value
        return obj

    def reject_constant(name: str) -> Any:
        raise ValueError(f"invalid JSON constant: {name}")

    return json.loads(
        text, object_pairs_hook=hook, parse_constant=reject_constant
    )


def _read_input_file(path: str | Path, label: str) -> str:
    target = Path(path)
    if target.exists() and not target.is_file():
        raise ConfigError(f"{label} is not a regular file: {path}")
    return target.read_text(encoding="utf-8-sig")


def load_suite(path: str | Path) -> dict[str, Any]:
    try:
        data = _loads_no_dupes(_read_input_file(path, "suite file"))
    except FileNotFoundError as exc:
        raise ConfigError(f"suite file not found: {path}") from exc
    except (OSError, UnicodeDecodeError, RecursionError) as exc:
        raise ConfigError(f"cannot read suite file {path}: {exc}") from exc
    except ValueError as exc:
        raise ConfigError(f"suite file is not valid JSON: {exc}") from exc
    def _finite(value: Any) -> bool:
        stack = [value]
        while stack:
            node = stack.pop()
            if isinstance(node, float) and not math.isfinite(node):
                return False
            if isinstance(node, dict):
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
        return True

    if not _finite(data):
        raise ConfigError("suite contains a non-finite number (NaN/Infinity)")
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
                minimum = spec.get("minimum")
                arguments[key] = minimum if _is_number(minimum) else 1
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


def _http_error_message(exc: urllib.error.HTTPError, timeout: float = 5) -> str:
    message = ""
    _watchdog = _socket_watchdog(
        type("R", (), {"fp": exc.fp})(), min(5.0, timeout)
    ) if getattr(exc, "fp", None) is not None else None
    try:
        chunks: list[bytes] = []
        total = 0
        deadline = time.perf_counter() + min(5.0, timeout)
        while total <= 65536 and time.perf_counter() < deadline:
            try:
                exc.fp.fp.raw._sock.settimeout(  # type: ignore[attr-defined]
                    max(0.05, deadline - time.perf_counter())
                )
            except Exception:
                pass
            chunk = exc.read1(8192) if hasattr(exc, "read1") else exc.read(8192)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        raw = b"".join(chunks).decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            err = parsed.get("error") if isinstance(parsed, dict) else None
            if isinstance(err, dict):
                message = str(err.get("message") or "")
            elif isinstance(err, str):
                message = err
        except (ValueError, RecursionError):
            message = raw.strip()
    except Exception:
        pass
    if _watchdog is not None:
        _watchdog.cancel()
    suffix = f": {message}" if message else ""
    return f"HTTP {exc.code}{suffix}"


class _RedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects without leaking the API key: Authorization
    is stripped when the host changes or the scheme downgrades
    https->http, and 307/308 keep the POST body intact."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code in (307, 308):
            new = urllib.request.Request(
                newurl, data=req.data, headers={k: v for k, v in req.header_items() if k.lower() != "host"},
                method=req.get_method(),
            )
        else:
            new = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new is None:
                return None
        old = urllib.parse.urlparse(req.full_url)
        target = urllib.parse.urlparse(newurl)
        if target.scheme.lower() not in ("http", "https"):
            return None
        if old.netloc != target.netloc or (
            old.scheme == "https" and target.scheme == "http"
        ):
            new.remove_header("Authorization")
        return new


def _default_opener(request: Any, timeout: float) -> Any:
    """Open with a total deadline for the header phase: socket
    timeout alone is per-recv, so a header drip could hang past
    the configured timeout."""
    opener = urllib.request.build_opener(_RedirectHandler())
    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            outcome["response"] = opener.open(request, timeout=timeout)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(
            f"overall timeout {timeout}s exceeded waiting for headers"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["response"]


def _socket_watchdog(response: Any, seconds: float) -> Any:
    """Close the socket at an absolute deadline. Per-recv socket
    timeouts reset on every dripped byte, so chunked-framing drip
    (chunk-size line / trailer) would otherwise hang forever
    inside http.client's internal readline."""
    sock = None
    for candidate in (
        lambda: response.fp.raw._sock,
        lambda: response.fp.fp.raw._sock,
    ):
        try:
            sock = candidate()  # type: ignore[operator]
            break
        except Exception:
            continue
    if sock is None:
        return None
    def _shutdown(sock: Any) -> None:
        try:
            sock.shutdown(2)
        except Exception:
            pass
        try:
            sock.close()
        except Exception:
            pass

    timer = threading.Timer(max(0.05, seconds), lambda: _shutdown(sock))
    timer.daemon = True
    timer.start()
    return timer

def _read_body(response: Any, deadline: float,
               clock: Callable[[], float]) -> bytes:
    """Read a response body under a total deadline (socket timeout
    alone is per-recv, so a dripping body could hang forever) and
    a size cap; decompress gzip when the server used it."""
    chunks: list[bytes] = []
    total = 0
    _watchdog = _socket_watchdog(response, deadline - clock())
    try:
        return _read_body_inner(response, deadline, clock, chunks, total)
    finally:
        if _watchdog is not None:
            _watchdog.cancel()


def _read_body_inner(response: Any, deadline: float,
                     clock: Callable[[], float],
                     chunks: list, total: int) -> bytes:
    while True:
        if clock() > deadline:
            raise TimeoutError("overall timeout exceeded reading body")
        try:
            sock = response.fp.raw._sock  # type: ignore[attr-defined]
            sock.settimeout(max(0.05, deadline - clock()))
        except Exception:
            pass
        if hasattr(response, "read1"):
            chunk = response.read1(65536)
        else:
            chunk = response.read()
            chunks.append(chunk)
            break
        if not chunk:
            break
        total += len(chunk)
        if total > 32 * 1024 * 1024:
            raise ValueError("response body exceeds 32 MiB cap")
        chunks.append(chunk)
    body = b"".join(chunks)
    headers_cl = getattr(response, "headers", None)
    if headers_cl is not None and "chunked" not in (
        headers_cl.get("Transfer-Encoding", "") or ""
    ).lower():
        declared = headers_cl.get("Content-Length")
        if declared is not None:
            try:
                if len(body) < int(declared):
                    raise ConnectionError(
                        "connection closed before Content-Length bytes arrived"
                    )
            except ValueError:
                pass
    encoding = ""
    headers = getattr(response, "headers", None)
    if headers is not None:
        encoding = headers.get("Content-Encoding", "") or ""
    if "gzip" in encoding.lower():
        decompressor = zlib.decompressobj(wbits=31)
        try:
            parts = [decompressor.decompress(body, 32 * 1024 * 1024 + 1)]
            total_out = len(parts[0])
            members = 0
            while decompressor.unconsumed_tail or decompressor.unused_data:
                if total_out > 32 * 1024 * 1024:
                    break
                if clock() > deadline:
                    raise TimeoutError("overall timeout exceeded reading body")
                members += 1
                if members > 1000:
                    raise ValueError("too many gzip members")
                rest = decompressor.unconsumed_tail or decompressor.unused_data
                if decompressor.unused_data:
                    decompressor = zlib.decompressobj(wbits=31)
                part = decompressor.decompress(
                    rest, 32 * 1024 * 1024 + 1 - total_out
                )
                parts.append(part)
                total_out += len(part)
            body = b"".join(parts)
        except zlib.error as exc:
            raise ValueError(f"corrupt gzip body: {exc}") from exc
        if len(body) > 32 * 1024 * 1024:
            raise ValueError("decompressed body exceeds 32 MiB cap")
        if not decompressor.eof:
            raise ValueError("truncated gzip body")
    return body


def _scrub_result(result: dict[str, Any], scrub: Callable[[str], str]) -> dict[str, Any]:
    """Scrub the API key from every string in the result, however
    nested (usage notes, stream detail, dict tool arguments)."""
    if not isinstance(result.get("usage"), dict):
        result["usage"] = None
    if isinstance(result.get("usage"), dict):
        result["usage"] = {
            k: v for k, v in result["usage"].items()
            if k in ("prompt_tokens", "completion_tokens", "total_tokens")
            and _is_number(v)
        } or None
    if isinstance(result.get("error"), str):
        result["error"] = scrub(result["error"])[:500]
    if isinstance(result.get("finish_reason"), str):
        result["finish_reason"] = scrub(result["finish_reason"])[:100]
    elif result.get("finish_reason") is not None:
        result["finish_reason"] = scrub(str(result["finish_reason"]))[:100]
    for call in result.get("tool_calls") or []:
        if isinstance(call, dict):
            for key in ("name", "arguments"):
                if isinstance(call.get(key), str):
                    call[key] = scrub(call[key])[:10000]
                elif call.get(key) is not None and key == "name":
                    call[key] = scrub(str(call[key]))[:100]
                elif call.get(key) is not None:
                    rendered = json.dumps(
                        call[key], sort_keys=True, default=str
                    )
                    if len(rendered) > 10000:
                        call[key] = scrub(rendered)[:10000]
    if isinstance(result.get("tool_calls"), list):
        result["tool_calls"] = result["tool_calls"][:100]
    stream = result.get("stream")
    if isinstance(stream, dict) and isinstance(stream.get("detail"), str):
        stream["detail"] = scrub(stream["detail"])[:500]
    stack: list[tuple[Any, int]] = [(result, 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            for key in list(node.keys()):
                if isinstance(key, str) and scrub(key) != key:
                    node[scrub(key)] = node.pop(key)
            for key, value in list(node.items()):
                if isinstance(value, str):
                    node[key] = scrub(value)
                elif isinstance(value, (dict, list)):
                    stack.append((value, depth + 1))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                if isinstance(value, str):
                    node[index] = scrub(value)
                elif isinstance(value, (dict, list)):
                    stack.append((value, depth + 1))
    return result


def http_caller(
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    timeout: float,
    retries: int = 2,
    retry_base_delay: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    opener: Callable[..., Any] = _default_opener,
) -> Caller:
    """Caller for an OpenAI-compatible endpoint.

    HTTP 429 and 5xx are retried with exponential backoff plus jitter;
    the retry count is reported per attempt so rate limiting is visible
    in the score instead of silently absorbed.  ``sleep`` and ``opener``
    are injectable for tests.
    """
    url = base_url.rstrip("/") + "/chat/completions"

    def scrub(text: str) -> str:
        # A provider may echo the key back in an error body; it must
        # never land in a report file.
        return text.replace(api_key, "[redacted]") if len(api_key) >= 8 else text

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
                    body = json.loads(
                        _read_body(response, start + timeout, time.perf_counter)
                        .decode("utf-8")
                    )
                break
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if retryable and attempt < retries:
                    delay = min(retry_base_delay * (2 ** min(attempt, 30)), 30.0)
                    retry_after = (exc.headers.get("Retry-After")
                                   if exc.headers else None)
                    if retry_after:
                        try:
                            delay = max(delay, min(float(retry_after), 60.0))
                        except ValueError:
                            pass
                    delay = min(
                        delay + random.uniform(0, retry_base_delay * 0.25),
                        60.0,
                    )
                    sleep(delay)
                    attempt += 1
                    continue
                return _scrub_result(_error_result(start, scrub(_http_error_message(exc, timeout)), attempt), scrub)
            except (
                urllib.error.URLError, TimeoutError, json.JSONDecodeError,
                UnicodeDecodeError, OSError, http.client.HTTPException,
                ValueError, RecursionError,
            ) as exc:
                return _scrub_result(_error_result(start, scrub(str(exc)), attempt), scrub)
        return _scrub_result(_success_result(start, body, attempt), scrub)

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
    if isinstance(body.get("error"), (dict, str)) and not body.get("choices"):
        err = body["error"]
        message = err.get("message") if isinstance(err, dict) else err
        return _error_result(
            start, f"provider error: {message}", retries
        )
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
    if isinstance(value, float) and value.is_integer():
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
        if "type" in spec and not (
            isinstance(spec["type"], str) and _type_matches(value, spec["type"])
        ):
            failures.append(
                f"JSON schema: key '{key}' expected {spec['type']}, "
                f"got {_type_name(value)}"
            )
            continue
        if "enum" in spec and not any(
            value == option and isinstance(value, bool) == isinstance(option, bool)
            for option in spec["enum"]
        ):
            failures.append(f"JSON schema: key '{key}' value {value!r} not in enum {spec['enum']!r}")
        if "pattern" in spec and not isinstance(value, str):
            failures.append(
                f"JSON schema: key '{key}' pattern applies to strings, "
                f"got {_type_name(value)}"
            )
        elif "pattern" in spec:
            if not re.search(spec["pattern"], value):
                failures.append(f"JSON schema: key '{key}' does not match pattern {spec['pattern']!r}")
        if ("minimum" in spec or "maximum" in spec) and not _is_number(value):
            failures.append(
                f"JSON schema: key '{key}' numeric bounds apply to "
                f"numbers, got {_type_name(value)}"
            )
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
    try:
        return _loads_no_dupes(candidate)
    except RecursionError as exc:
        raise json.JSONDecodeError("JSON nested too deeply", candidate, 0) from exc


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
            return _loads_no_dupes(arguments), None
        except ValueError as exc:
            return None, f"arguments are not valid JSON ({exc})"
        except RecursionError:
            return None, "arguments JSON nested too deeply"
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
    calls = result.get("tool_calls") or []
    if not declared:
        if calls:
            return [
                "tool-call hallucinated-tool: model called "
                f"{[c.get('name') for c in calls]} but the case "
                "declares no tools"
            ]
        return []
    failures: list[str] = []
    names = [call.get("name") for call in calls]
    for name in names:
        if name not in declared:
            failures.append(
                f"tool-call hallucinated-tool: {name!r} is not one of the "
                f"declared tools {declared}"
            )
    if case.get("expect_no_tool"):
        if not calls and result.get("finish_reason") in (
            "tool_calls", "function_call"
        ):
            failures.append(
                "tool-call over-trigger: finish_reason says tool call "
                "but a plain text answer was expected"
            )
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
        elif expected in names:
            extra = [n for n in names if n in declared and n != expected]
            if names.count(expected) > 1:
                failures.append(
                    f"tool-call extra-tool: expected exactly one call "
                    f"to {expected!r}, got {names.count(expected)}"
                )
            if extra:
                failures.append(
                    f"tool-call extra-tool: expected only {expected!r}, "
                    f"model also called {extra}"
                )
        if calls and expected not in names:
            wrong = [n for n in names if n in declared]
            if wrong:
                failures.append(
                    f"tool-call wrong-tool: expected {expected!r}, "
                    f"model called {wrong}"
                )
        finish = result.get("finish_reason")
        if calls and finish is not None and finish not in (
            "tool_calls", "function_call"
        ):
            failures.append(
                "tool-call wrong-finish-reason: expected "
                f"'tool_calls', got {finish!r}"
            )
    schema = case.get("tool_args_schema")
    for call in calls:
        arguments, error = _parse_tool_arguments(call)
        if error is None and not isinstance(arguments, dict):
            error = "arguments must be a JSON object"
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
    if result.get("finish_reason") == "content_filter":
        failures.append(
            "response stopped by content filter "
            "(finish_reason=content_filter)"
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
        except (ValueError, RecursionError):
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


def _similarity(a: str, b: str) -> float:
    """Word-multiset Dice similarity: fast and sane on long or
    repetitive answers where difflib alignment collapses."""
    if a == b:
        return 1.0
    from collections import Counter

    a = re.sub(r"[*_`#>\[\](){}|~]", "", a).strip().strip(".!?,;:")
    b = re.sub(r"[*_`#>\[\](){}|~]", "", b).strip().strip(".!?,;:")
    if a.lower() == b.lower():
        return 1.0
    if len(a.split()) < 3 or len(b.split()) < 3:
        grams_a = Counter(a[i:i + 2] for i in range(len(a) - 1)) or Counter(a)
        grams_b = Counter(b[i:i + 2] for i in range(len(b) - 1)) or Counter(b)
        total = sum(grams_a.values()) + sum(grams_b.values())
        return 2 * sum((grams_a & grams_b).values()) / total if total else 0.0
    words_a = Counter(re.findall(r"\w+", a.lower(), re.UNICODE))
    words_b = Counter(re.findall(r"\w+", b.lower(), re.UNICODE))
    total = sum(words_a.values()) + sum(words_b.values())
    if not total:
        return 0.0
    overlap = sum((words_a & words_b).values())
    return 2 * overlap / total


def _canonical_tool_calls(attempt: dict[str, Any]) -> str:
    parts = []
    for call in attempt.get("tool_calls") or []:
        arguments, error = _parse_tool_arguments(call)
        rendered = (
            json.dumps(arguments, sort_keys=True)
            if error is None else str(call.get("arguments"))
        )
        parts.append(f"{call.get('name')}({rendered})")
    return " ".join(parts)


def consistency(texts: list[str]) -> float:
    """Average pairwise similarity of normalized responses, 0.0-1.0.

    Identical texts short-circuit and pair count is capped by
    deterministic stride sampling, so repeat=1000 cannot turn this
    into minutes of quadratic difflib work.
    """
    normalized = [" ".join(t.lower().split())[:2000] for t in texts]
    if not normalized or not any(normalized):
        return 0.0
    if len(normalized) == 1:
        return 1.0
    if len(set(normalized)) == 1:
        return 1.0
    # Weighted by distinct values: proportion matters (half the
    # answers divergent scores far below one divergent), and the
    # result is order-invariant.
    from collections import Counter

    counts = Counter(normalized)
    distinct = sorted(counts)
    if len(distinct) == 1:
        return 1.0
    total_pairs = len(normalized) * (len(normalized) - 1) / 2
    weighted = 0.0
    if len(distinct) <= 50:
        for i, a in enumerate(distinct):
            weighted += counts[a] * (counts[a] - 1) / 2
            for b in distinct[i + 1:]:
                ratio = _similarity(a, b)
                weighted += counts[a] * counts[b] * ratio
    else:
        # Many distinct: seeded random attempt-pair sampling.
        # Deterministic for a given multiset (sorted first), and
        # unbiased under skewed counts.
        ordered = sorted(normalized)
        n = len(ordered)
        rng = random.Random(20261221)
        sampled = 0.0
        taken = 500
        for _ in range(taken):
            i, j = rng.sample(range(n), 2)
            sampled += _similarity(ordered[i], ordered[j])
        return round(sampled / taken, 4)
    return round(weighted / total_pairs, 4)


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
    def clean(value: Any) -> int:
        if isinstance(value, bool):
            return 0
        if isinstance(value, int):
            return min(max(0, value), 10**12)
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.isascii() and stripped.isdigit() and len(stripped) <= 15:
                return min(int(stripped), 10**12)
            return 0
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return min(max(0, int(value)), 10**12)
        return 0

    return clean(prompt), clean(completion)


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
            latency = result.get("latency_ms")
            result["latency_ms"] = (
                float(latency)
                if _is_number(latency) and latency >= 0 else 0.0
            )
            if not isinstance(result.get("text"), str):
                result["text"] = "" if result.get("text") is None else str(result["text"])
            result.setdefault("finish_reason", None)
            result.setdefault("retries", 0)
            result.setdefault("tool_calls", [])
            failures = check_response(case, result)
            failures = [f[:500] for f in failures[:50]] + (
                [f"+{len(failures) - 50} more failures"]
                if len(failures) > 50 else []
            )
            attempts.append({**result, "failures": failures, "passed": not failures})
        successes = [a for a in attempts if not a.get("error")]
        success_rate = len(successes) / repeat
        pass_rate = sum(1 for a in attempts if a["passed"]) / repeat
        consist = consistency([
            "tool:" + _canonical_tool_calls(a)
            if declared_tool_names(case) and not case.get("expect_no_tool")
            and a.get("tool_calls")
            else "text:" + a["text"].strip()
            for a in attempts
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
    if not math.isfinite(cost):
        cost = 1e308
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
        "estimated_cost_usd": round(cost, 10),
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
        data = _loads_no_dupes(_read_input_file(path, "baseline file"))
    except FileNotFoundError as exc:
        raise ConfigError(f"baseline file not found: {path}") from exc
    except (OSError, UnicodeDecodeError, RecursionError) as exc:
        raise ConfigError(f"cannot read baseline file {path}: {exc}") from exc
    except ValueError as exc:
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
    cases = data.get("cases")
    if not isinstance(cases, list) or not all(
        isinstance(c, dict) and isinstance(c.get("id"), str)
        and _is_number(c.get("score"))
        for c in cases
    ):
        raise ConfigError('baseline "cases" must list objects with "id" and numeric "score"')
    if not (0 <= data["overall_score"] <= 100) or not all(
        0 <= c["score"] <= 100 for c in cases
    ):
        raise ConfigError('baseline scores must be between 0 and 100')
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise ConfigError('baseline "cases" contains duplicate case ids')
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
    text = str(value).encode("utf-8", "replace").decode("utf-8")
    text = "".join(
        ch if ch == "\t" or ord(ch) >= 32 and not 127 <= ord(ch) <= 159
        and ord(ch) not in (0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
                            0x2066, 0x2067, 0x2068, 0x2069, 0x200B,
                            0x200C, 0x200D, 0xFEFF, 0x061C, 0x200E, 0x200F, 0x2060, 0x2028, 0x2029)
        else " "
        for ch in text
    )
    return (
        text.replace("\\", "\\\\").replace("|", "\\|").replace("`", "'")
        .replace("[", "\\[").replace("]", "\\]")
        .replace("<", "&lt;").replace(">", "&gt;")
        .replace("\r", " ").replace("\n", " ")
    )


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
        lines += [
            f"- `{_md_cell(case_id)}`: {_md_cell(failure)}"
            for case_id, failure in failures
        ]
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
    parser = argparse.ArgumentParser(allow_abbrev=False, 
        prog="airt",
        description="Test how reliable an AI chat endpoint really is.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", allow_abbrev=False, help="write an example suite file")
    init.add_argument("path", nargs="?", default="suite.json")

    run = sub.add_parser("run", allow_abbrev=False, help="run a suite against an endpoint")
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
    for flag in ("temperature", "timeout", "retry_base_delay", "price_input",
                 "price_output", "max_cost_usd", "max_score_drop", "min_score"):
        value = getattr(args, flag)
        if value is not None and not math.isfinite(value):
            return f"--{flag.replace('_', '-')} must be a finite number"
    if not args.mock:
        try:
            parsed = urllib.parse.urlparse(args.base_url)
            hostname = parsed.hostname
            port = parsed.port
        except ValueError:
            return "--base-url is not a valid URL"
        if port is not None and not 1 <= port <= 65535:
            return "--base-url port must be between 1 and 65535"
        if not hostname:
            return "--base-url must include a host"
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc \
                or parsed.username or parsed.password \
                or parsed.query or parsed.fragment \
                or any(ch.isspace() for ch in args.base_url):
            return "--base-url must be an http(s) URL with a host"
    if not 0 <= args.min_score <= 100:
        return "--min-score must be between 0 and 100"
    if args.retries > 20:
        return "--retries must be <= 20"
    if not 0 <= args.temperature <= 2:
        return "--temperature must be between 0 and 2"
    if args.timeout > 3600:
        return "--timeout must be <= 3600"
    if args.price_input > 1e6 or args.price_output > 1e6:
        return "--price-input/--price-output must be <= 1000000"
    if args.retry_base_delay > 60:
        return "--retry-base-delay must be <= 60"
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


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats anywhere (raw provider usage or
    tool arguments can carry NaN/Infinity) so the JSON report is
    valid for strict parsers. Iterative with a depth cap, so
    hostile nesting cannot crash report writing."""
    def convert(node: Any, depth: int) -> Any:
        if isinstance(node, float) and not math.isfinite(node):
            return None
        if depth > 100:
            return "[truncated: nested too deeply]"
        if isinstance(node, dict):
            return {k: convert(v, depth + 1) for k, v in node.items()}
        if isinstance(node, list):
            return [convert(v, depth + 1) for v in node]
        return node

    return convert(value, 0)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        path = Path(args.path)
        if path.exists():
            print(f"refusing to overwrite existing file: {path}", file=sys.stderr)
            return 2
        try:
            path.write_text(json.dumps(EXAMPLE_SUITE, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {path}: {exc}", file=sys.stderr)
            return 2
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
        print(f"error: {_md_cell(exc)}", file=sys.stderr)
        return 2

    models = list(dict.fromkeys(
        args.model or (["mock"] if args.mock else ["gpt-4o-mini"])
    ))
    api_key = ""
    if not args.mock:
        api_key = os.environ.get(args.api_key_env, "").strip()
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in api_key):
            print(
                f"error: ${args.api_key_env} contains control characters",
                file=sys.stderr,
            )
            return 2
        if not api_key:
            print(
                f"error: ${args.api_key_env} is not set "
                "(or use --mock for an offline demo)",
                file=sys.stderr,
            )
            return 2

    def _same_file(a: str, b: str | None) -> bool:
        if not b:
            return False
        if Path(a).resolve() == Path(b).resolve():
            return True
        try:
            return Path(a).exists() and Path(b).exists() and \
                Path(a).samefile(Path(b))
        except OSError:
            return False

    for out_path in (args.report, args.json_path):
        if out_path and Path(out_path).exists() \
                and not Path(out_path).is_file():
            print(f"error: output path {out_path} is not a regular file",
                  file=sys.stderr)
            return 2
        if out_path and not Path(out_path).parent.is_dir():
            print(f"error: output directory does not exist: {Path(out_path).parent}",
                  file=sys.stderr)
            return 2
        if out_path and (_same_file(out_path, args.suite)
                         or _same_file(out_path, args.baseline)):
            print(
                f"error: output path {out_path} would overwrite an input file",
                file=sys.stderr,
            )
            return 2
    if args.report and args.json_path and \
            _same_file(args.report, args.json_path):
        print("error: --report and --json must be different files",
              file=sys.stderr)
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
    try:
        if args.report:
            Path(args.report).write_text(markdown, encoding="utf-8")
        if args.json_path:
            Path(args.json_path).write_text(
                json.dumps(_json_safe(payload), indent=2, allow_nan=False)
                + "\n", encoding="utf-8"
            )
    except OSError as exc:
        print(f"error: cannot write output file: {exc}", file=sys.stderr)
        return 2
    return _gate(reports, args)


def _gate(reports: list[dict[str, Any]], args: argparse.Namespace) -> int:
    failed = False
    for report in reports:
        label = _md_cell(report.get("model") or "model")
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
    total_cost = sum(r["estimated_cost_usd"] for r in reports)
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
        f"{_md_cell(r.get('model'))}={r['overall_score']}" for r in reports
    )
    print(f"PASS: {scores} >= min-score {args.min_score}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(141)
