import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_reliability_tester.cli import (  # noqa: E402
    ConfigError,
    _consume_stream,
    _success_result,
    check_response,
    check_tool_calls,
    check_stream,
    iter_sse_data,
    check_tool_calls,
    compare_baseline,
    consistency,
    http_caller,
    load_baseline,
    load_suite,
    main,
    mock_caller,
    percentile,
    render_compare_markdown,
    render_markdown,
    run_suite,
    stream_summary,
    validate_json_schema,
)


def fake_caller_factory(texts):
    iterator = iter(texts)

    def call(prompt):
        return {"text": next(iterator), "latency_ms": 5.0, "usage": None, "error": None}

    return call


class CheckResponseTests(unittest.TestCase):
    def test_contains_and_json_pass(self):
        case = {"contains": ["Jakarta"], "expect_json": True}
        result = {"text": '{"city": "Jakarta"}', "latency_ms": 1, "error": None}
        self.assertEqual(check_response(case, result), [])

    def test_failures_are_named(self):
        case = {"contains": ["Jakarta"], "not_contains": ["sorry"],
                "expect_json": True, "max_latency_ms": 10}
        result = {"text": "sorry, no idea", "latency_ms": 999, "error": None}
        failures = check_response(case, result)
        self.assertEqual(len(failures), 4)

    def test_request_error_short_circuits(self):
        result = {"text": "", "latency_ms": 1, "error": "boom"}
        self.assertEqual(check_response({}, result), ["request error: boom"])


class ConsistencyTests(unittest.TestCase):
    def test_identical_is_one(self):
        self.assertEqual(consistency(["Hello world", "hello  world"]), 1.0)

    def test_empty_is_zero(self):
        self.assertEqual(consistency(["", "  "]), 0.0)

    def test_different_is_below_one(self):
        self.assertLess(consistency(["Jakarta", "completely different text"]), 0.6)


class RunSuiteTests(unittest.TestCase):
    def test_perfect_mock_scores_high(self):
        suite = {"name": "t", "cases": [
            {"id": "cap", "prompt": "What is the capital of Indonesia?",
             "repeat": 3, "contains": ["Jakarta"]}]}
        report = run_suite(suite, mock_caller)
        self.assertEqual(report["overall_score"], 100.0)
        self.assertEqual(report["grade"], "A")

    def test_flaky_answers_lose_points(self):
        suite = {"name": "t", "cases": [
            {"id": "x", "prompt": "q", "repeat": 2, "contains": ["yes"]}]}
        report = run_suite(suite, fake_caller_factory(["yes", "no"]))
        self.assertLess(report["overall_score"], 80)


class CliTests(unittest.TestCase):
    def test_init_then_run_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite_path = str(Path(tmp) / "suite.json")
            self.assertEqual(main(["init", suite_path]), 0)
            self.assertEqual(main(["init", suite_path]), 2)  # no overwrite
            self.assertEqual(main(["run", suite_path, "--mock"]), 0)

    def test_missing_suite_is_config_error(self):
        with self.assertRaises(ConfigError):
            load_suite("/nonexistent/suite.json")

    def test_example_suite_file_is_valid(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "suite.json"
        suite = load_suite(example)
        self.assertGreaterEqual(len(suite["cases"]), 3)
        json.dumps(suite)  # must stay JSON-serializable


SCHEMA = {
    "required": ["answer", "confidence"],
    "properties": {
        "answer": {"type": "string", "enum": ["ok", "fail"], "pattern": "^o"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "count": {"type": "integer"},
        "flag": {"type": "boolean"},
    },
    "additional_properties": False,
}


class JsonSchemaTests(unittest.TestCase):
    def test_valid_document_passes(self):
        data = {"answer": "ok", "confidence": 0.5, "count": 2, "flag": True}
        self.assertEqual(validate_json_schema(data, SCHEMA), [])

    def test_missing_required_key_named(self):
        failures = validate_json_schema({"answer": "ok"}, SCHEMA)
        self.assertIn("missing required key 'confidence'", failures[0])

    def test_wrong_type_named(self):
        data = {"answer": "ok", "confidence": "high"}
        failures = validate_json_schema(data, SCHEMA)
        self.assertTrue(any("expected number, got string" in f for f in failures))

    def test_bool_is_not_integer_or_number(self):
        data = {"answer": "ok", "confidence": True, "count": True}
        failures = validate_json_schema(data, SCHEMA)
        self.assertEqual(len(failures), 2)

    def test_enum_pattern_and_bounds(self):
        data = {"answer": "fail", "confidence": 1.5}
        failures = validate_json_schema(data, SCHEMA)
        self.assertTrue(any("does not match pattern" in f for f in failures))
        self.assertTrue(any("above maximum" in f for f in failures))
        data = {"answer": "maybe", "confidence": -1}
        failures = validate_json_schema(data, SCHEMA)
        self.assertTrue(any("not in enum" in f for f in failures))
        self.assertTrue(any("below minimum" in f for f in failures))

    def test_additional_properties_rejected(self):
        data = {"answer": "ok", "confidence": 0.5, "surprise": 1}
        failures = validate_json_schema(data, SCHEMA)
        self.assertTrue(any("unexpected key 'surprise'" in f for f in failures))

    def test_non_object_document(self):
        failures = validate_json_schema([1, 2], SCHEMA)
        self.assertIn("expected object, got array", failures[0])

    def test_schema_checked_via_check_response(self):
        case = {"json_schema": SCHEMA}
        good = {"text": '{"answer": "ok", "confidence": 0.9}',
                "latency_ms": 1, "error": None}
        self.assertEqual(check_response(case, good), [])
        bad = {"text": "not json", "latency_ms": 1, "error": None}
        self.assertIn("response is not valid JSON", check_response(case, bad))


class ConfigHardeningTests(unittest.TestCase):
    def load(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_suite(path)

    def assert_bad(self, case, fragment):
        with self.assertRaises(ConfigError) as ctx:
            self.load({"cases": [case]})
        self.assertIn(fragment, str(ctx.exception))

    def test_repeat_must_be_positive_int_not_bool(self):
        for bad in (True, 0, -1, 1.5, "3"):
            self.assert_bad({"prompt": "q", "repeat": bad}, '"repeat"')

    def test_contains_must_be_list_of_strings(self):
        self.assert_bad({"prompt": "q", "contains": "Jakarta"}, '"contains"')
        self.assert_bad({"prompt": "q", "not_contains": [1]}, '"not_contains"')

    def test_invalid_regex_rejected(self):
        self.assert_bad({"prompt": "q", "regex": "([unclosed"}, '"regex" is invalid')

    def test_max_latency_must_be_non_negative_number(self):
        self.assert_bad({"prompt": "q", "max_latency_ms": -5}, '"max_latency_ms"')
        self.assert_bad({"prompt": "q", "max_latency_ms": True}, '"max_latency_ms"')

    def test_bool_fields_must_be_bool(self):
        self.assert_bad({"prompt": "q", "expect_json": "yes"}, '"expect_json"')
        self.assert_bad({"prompt": "q", "expect_consistency": 1},
                        '"expect_consistency"')

    def test_unknown_case_key_named(self):
        self.assert_bad({"prompt": "q", "contians": []}, "contians")

    def test_prompt_must_be_non_empty_string(self):
        for bad in ("", "   ", 42, None):
            self.assert_bad({"prompt": bad}, '"prompt"')

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ConfigError) as ctx:
            self.load({"cases": [
                {"id": "a", "prompt": "q"}, {"id": "a", "prompt": "r"}]})
        self.assertIn('duplicate case id "a"', str(ctx.exception))

    def test_json_schema_must_be_valid_object(self):
        self.assert_bad({"prompt": "q", "json_schema": []}, '"json_schema"')
        self.assert_bad(
            {"prompt": "q", "json_schema": {"properties": {"x": {"type": "date"}}}},
            "unknown type",
        )
        self.assert_bad(
            {"prompt": "q", "json_schema": {"bogus": {}}}, "bogus")

    def test_unknown_suite_key_rejected(self):
        with self.assertRaises(ConfigError):
            self.load({"cases": [{"prompt": "q"}], "casez": []})


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps(self.body).encode("utf-8")


def ok_body(text="hello", finish_reason="stop", content=None):
    return {
        "choices": [{
            "message": {"content": text if content is None else content},
            "finish_reason": finish_reason,
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                  "total_tokens": 15},
    }


def http_error(code, message="slow down"):
    body = json.dumps({"error": {"message": message}}).encode("utf-8")
    return urllib.error.HTTPError(
        "https://example.test", code, "err", {}, io.BytesIO(body))


class HttpCallerTests(unittest.TestCase):
    def make_caller(self, outcomes, sleeps, retries=2):
        iterator = iter(outcomes)

        def opener(request, timeout=None):
            outcome = next(iterator)
            if isinstance(outcome, Exception):
                raise outcome
            return FakeResponse(outcome)

        return http_caller(
            "https://example.test/v1", "m", "key", 0.0, 5,
            retries=retries, retry_base_delay=0.5,
            sleep=sleeps.append, opener=opener,
        )

    def test_retry_429_then_success(self):
        sleeps = []
        caller = self.make_caller(
            [http_error(429), http_error(503), ok_body()], sleeps)
        result = caller("q")
        self.assertIsNone(result["error"])
        self.assertEqual(result["text"], "hello")
        self.assertEqual(result["retries"], 2)
        self.assertEqual(len(sleeps), 2)
        self.assertGreater(sleeps[1], sleeps[0])  # backoff grows

    def test_retries_exhausted_reports_http_message(self):
        sleeps = []
        caller = self.make_caller(
            [http_error(429, "rate limited hard")] * 3, sleeps)
        result = caller("q")
        self.assertIn("HTTP 429", result["error"])
        self.assertIn("rate limited hard", result["error"])
        self.assertEqual(result["retries"], 2)

    def test_client_error_not_retried(self):
        sleeps = []
        caller = self.make_caller([http_error(400, "bad model")], sleeps)
        result = caller("q")
        self.assertIn("HTTP 400: bad model", result["error"])
        self.assertEqual(sleeps, [])

    def test_content_parts_are_joined(self):
        sleeps = []
        parts = [{"type": "text", "text": "Hel"},
                 {"type": "image_url", "image_url": {}},
                 {"type": "text", "text": "lo"}]
        caller = self.make_caller([ok_body(content=parts)], sleeps)
        self.assertEqual(caller("q")["text"], "Hello")

    def test_finish_reason_length_is_truncation_failure(self):
        sleeps = []
        caller = self.make_caller(
            [ok_body(text="partial ans", finish_reason="length")], sleeps)
        result = caller("q")
        self.assertEqual(result["finish_reason"], "length")
        failures = check_response({}, result)
        self.assertTrue(any("truncated" in f for f in failures))


class MetricsTests(unittest.TestCase):
    def test_percentile_p50_p95(self):
        values = [float(v) for v in range(1, 101)]
        self.assertEqual(percentile(values, 50), 50.5)
        self.assertAlmostEqual(percentile(values, 95), 95.05)
        self.assertEqual(percentile([], 95), 0.0)
        self.assertEqual(percentile([7.0], 95), 7.0)

    def test_tokens_and_cost_summed(self):
        suite = {"name": "t", "cases": [
            {"id": "x", "prompt": "q", "repeat": 2}]}
        sleeps = []
        caller = HttpCallerTests().make_caller(
            [ok_body(), ok_body()], sleeps)
        report = run_suite(suite, caller, model="m",
                           price_input=1.0, price_output=2.0)
        self.assertEqual(report["total_tokens"], 30)
        # 20 prompt tokens @ $1/1M + 10 completion @ $2/1M
        self.assertAlmostEqual(report["estimated_cost_usd"], 0.00004)
        self.assertIn("latency_ms_p95", report["cases"][0])

    def test_markdown_escapes_pipe_and_newline_in_id(self):
        suite = {"name": "t", "cases": [
            {"id": "a|b\nc", "prompt": "q"}]}
        report = run_suite(suite, mock_caller)
        markdown = render_markdown(report)
        self.assertIn("a\\|b c", markdown)


class BaselineTests(unittest.TestCase):
    def report(self, score, case_score=None):
        return {"overall_score": score, "cases": [
            {"id": "x", "score": score if case_score is None else case_score}]}

    def test_small_drop_passes(self):
        result = compare_baseline(self.report(97), self.report(100), 5.0)
        self.assertFalse(result["regressed"])
        self.assertEqual(result["delta"], -3.0)
        self.assertEqual(result["case_deltas"][0]["delta"], -3.0)

    def test_big_drop_regresses(self):
        result = compare_baseline(self.report(90), self.report(100), 5.0)
        self.assertTrue(result["regressed"])

    def test_invalid_baseline_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.json"
            path.write_text('{"overall_score": "high"}', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_baseline(path)
            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_baseline(path)
        with self.assertRaises(ConfigError):
            load_baseline("/nonexistent/base.json")


class CliGateTests(unittest.TestCase):
    def write_suite(self, tmp):
        path = Path(tmp) / "suite.json"
        path.write_text(json.dumps({"name": "t", "cases": [
            {"id": "cap", "prompt": "What is the capital of Indonesia?",
             "repeat": 2, "contains": ["Jakarta"]}]}), encoding="utf-8")
        return str(path)

    def test_compare_two_mock_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            out = Path(tmp) / "report.json"
            code = main(["run", suite, "--mock",
                         "--model", "alpha", "--model", "beta",
                         "--json", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(
                [m["model"] for m in payload["models"]], ["alpha", "beta"])

    def test_max_cost_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            code = main(["run", suite, "--mock",
                         "--price-input", "1000000",
                         "--price-output", "1000000",
                         "--max-cost-usd", "0.01"])
            self.assertEqual(code, 1)

    def test_baseline_regression_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            baseline = Path(tmp) / "base.json"
            baseline.write_text(json.dumps(
                {"overall_score": 100.0,
                 "cases": [{"id": "cap", "score": 100.0}]}),
                encoding="utf-8")
            # Mock scores 100, so no drop: passes.
            self.assertEqual(
                main(["run", suite, "--mock", "--baseline", str(baseline)]), 0)
            # Same baseline, but the suite now expects a wrong answer:
            # score drops far past the allowed regression.
            Path(suite).write_text(json.dumps({"name": "t", "cases": [
                {"id": "cap", "prompt": "What is the capital of Indonesia?",
                 "repeat": 2, "contains": ["Bandung"]}]}),
                encoding="utf-8")
            self.assertEqual(
                main(["run", suite, "--mock", "--baseline", str(baseline),
                      "--min-score", "0"]), 1)

    def test_invalid_baseline_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            baseline = Path(tmp) / "base.json"
            baseline.write_text('{"nope": true}', encoding="utf-8")
            self.assertEqual(
                main(["run", suite, "--mock", "--baseline", str(baseline)]), 2)

    def test_invalid_numeric_args_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = self.write_suite(tmp)
            self.assertEqual(
                main(["run", suite, "--mock", "--retries", "-1"]), 2)
            self.assertEqual(
                main(["run", suite, "--mock", "--price-input", "-1"]), 2)


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}
SEARCH = {
    "type": "function",
    "function": {"name": "search_web", "parameters": {"type": "object"}},
}
TOOL_CASE = {
    "id": "weather", "prompt": "Weather in Jakarta?", "repeat": 2,
    "tools": [WEATHER, SEARCH], "expect_tool": "get_weather",
    "tool_args_schema": {
        "required": ["city"],
        "properties": {"city": {"type": "string", "enum": ["Jakarta"]}},
    },
}


def tool_result(name="get_weather", arguments='{"city": "Jakarta"}',
                finish_reason="tool_calls", text=""):
    calls = [] if name is None else [{"name": name, "arguments": arguments}]
    return {"text": text, "tool_calls": calls, "latency_ms": 1,
            "error": None, "finish_reason": finish_reason}


class ToolCallCheckTests(unittest.TestCase):
    def test_valid_call_passes_and_empty_text_is_fine(self):
        self.assertEqual(check_response(TOOL_CASE, tool_result()), [])

    def test_arguments_as_object_pass(self):
        result = tool_result(arguments={"city": "Jakarta"})
        self.assertEqual(check_tool_calls(TOOL_CASE, result), [])

    def test_no_call_named(self):
        failures = check_tool_calls(
            TOOL_CASE, tool_result(name=None, text="It is sunny.",
                                   finish_reason="stop"))
        self.assertTrue(any("no-call" in f for f in failures))

    def test_wrong_tool_named(self):
        failures = check_tool_calls(TOOL_CASE, tool_result(name="search_web"))
        self.assertTrue(any("wrong-tool" in f for f in failures))

    def test_hallucinated_tool_named(self):
        failures = check_tool_calls(TOOL_CASE, tool_result(name="get_forecast"))
        self.assertTrue(any("hallucinated-tool" in f for f in failures))

    def test_bad_json_arguments_named(self):
        failures = check_tool_calls(
            TOOL_CASE, tool_result(arguments='{"city": '))
        self.assertTrue(any("bad-args" in f and "not valid JSON" in f
                            for f in failures))

    def test_schema_violating_arguments_named(self):
        failures = check_tool_calls(
            TOOL_CASE, tool_result(arguments='{"city": "Bandung"}'))
        self.assertTrue(any("bad-args" in f and "not in enum" in f
                            for f in failures))
        failures = check_tool_calls(TOOL_CASE, tool_result(arguments="{}"))
        self.assertTrue(any("missing required key 'city'" in f
                            for f in failures))

    def test_expect_no_tool_pass_and_over_trigger(self):
        case = {"tools": [WEATHER], "expect_no_tool": True}
        plain = {"text": "hello", "tool_calls": [], "latency_ms": 1,
                 "error": None, "finish_reason": "stop"}
        self.assertEqual(check_tool_calls(case, plain), [])
        failures = check_tool_calls(case, tool_result())
        self.assertTrue(any("over-trigger" in f for f in failures))

    def test_wrong_finish_reason_named(self):
        failures = check_tool_calls(
            TOOL_CASE, tool_result(finish_reason="stop"))
        self.assertTrue(any("wrong-finish-reason" in f for f in failures))

    def test_tools_without_expectation_still_flag_hallucination(self):
        case = {"tools": [WEATHER]}
        self.assertEqual(check_tool_calls(case, tool_result()), [])
        failures = check_tool_calls(case, tool_result(name="nope"))
        self.assertTrue(any("hallucinated-tool" in f for f in failures))


class ToolConfigTests(unittest.TestCase):
    load = ConfigHardeningTests.load
    assert_bad = ConfigHardeningTests.assert_bad
    def test_expect_tool_requires_declared_tools(self):
        self.assert_bad({"prompt": "q", "expect_tool": "get_weather"},
                        '"expect_tool" requires "tools"')
        self.assert_bad(
            {"prompt": "q", "tools": [WEATHER], "expect_tool": "search_web"},
            "is not one of the declared tools")

    def test_tool_shape_validated(self):
        self.assert_bad({"prompt": "q", "tools": []}, '"tools"')
        self.assert_bad({"prompt": "q", "tools": [{"type": "function"}]},
                        '"function" object')
        self.assert_bad(
            {"prompt": "q", "tools": [WEATHER, WEATHER]},
            'duplicate tool name "get_weather"')
        bad = json.loads(json.dumps(WEATHER))
        bad["function"]["paramters"] = {}
        self.assert_bad({"prompt": "q", "tools": [bad]}, "paramters")

    def test_expect_no_tool_rules(self):
        self.assert_bad({"prompt": "q", "expect_no_tool": True},
                        '"expect_no_tool" requires "tools"')
        self.assert_bad(
            {"prompt": "q", "tools": [WEATHER], "expect_no_tool": True,
             "expect_tool": "get_weather"}, "contradict")
        self.assert_bad(
            {"prompt": "q", "tools": [WEATHER], "expect_no_tool": "yes"},
            '"expect_no_tool" must be true or false')

    def test_tool_args_schema_rules(self):
        self.assert_bad(
            {"prompt": "q", "tools": [WEATHER],
             "tool_args_schema": {"required": ["city"]}},
            '"tool_args_schema" requires "expect_tool"')
        self.assert_bad(
            {"prompt": "q", "tools": [WEATHER],
             "expect_tool": "get_weather",
             "tool_args_schema": {"properties": {"city": {"type": "date"}}}},
            "tool_args_schema property")


def tool_body(name="get_weather", arguments='{"city": "Jakarta"}',
              content=None):
    return {
        "choices": [{
            "message": {
                "content": content,
                "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                  "total_tokens": 15},
    }


class ToolHttpAndMockTests(unittest.TestCase):
    def test_http_sends_tools_and_parses_calls(self):
        sent = {}

        def opener(request, timeout=None):
            sent.update(json.loads(request.data.decode("utf-8")))
            return FakeResponse(tool_body())

        caller = http_caller("https://example.test/v1", "m", "key",
                             0.0, 5, opener=opener)
        result = caller("Weather?", TOOL_CASE)
        self.assertEqual(sent["tools"], TOOL_CASE["tools"])
        self.assertEqual(result["tool_calls"],
                         [{"name": "get_weather",
                           "arguments": '{"city": "Jakarta"}'}])
        self.assertEqual(check_response(TOOL_CASE, result), [])

    def test_http_parses_object_arguments_and_legacy_function_call(self):
        body = tool_body(arguments={"city": "Jakarta"})
        sleeps = []
        caller = HttpCallerTests().make_caller([body], sleeps)
        result = caller("Weather?", TOOL_CASE)
        self.assertEqual(result["tool_calls"][0]["arguments"],
                         {"city": "Jakarta"})
        legacy = {"choices": [{"message": {
            "content": None,
            "function_call": {"name": "get_weather",
                              "arguments": '{"city": "Jakarta"}'}},
            "finish_reason": "function_call"}],
            "usage": None}
        caller = HttpCallerTests().make_caller([legacy], sleeps)
        result = caller("Weather?", TOOL_CASE)
        self.assertEqual(result["tool_calls"][0]["name"], "get_weather")

    def test_mock_calls_expected_tool_and_respects_no_tool(self):
        result = mock_caller("Weather in Jakarta?", TOOL_CASE)
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(check_response(TOOL_CASE, result), [])
        quiet = mock_caller("Say hello.",
                            {"tools": [WEATHER], "expect_no_tool": True})
        self.assertEqual(quiet["tool_calls"], [])
        self.assertTrue(quiet["text"])

    def test_run_suite_tool_metrics_and_markdown(self):
        results = iter([tool_result(), tool_result(name="search_web")])

        def caller(prompt, case=None):
            return {**next(results), "usage": None, "retries": 0}

        suite = {"name": "t", "cases": [dict(TOOL_CASE)]}
        report = run_suite(suite, caller, model="m")
        self.assertEqual(report["tool_call_pass_rate"], 0.5)
        self.assertEqual(report["tool_failure_counts"], {"wrong-tool": 1})
        case = report["cases"][0]
        self.assertEqual(case["tool_call_pass_rate"], 0.5)
        markdown = render_markdown(report)
        self.assertIn("Tool-call pass rate: 50% overall", markdown)
        self.assertIn("wrong-tool x1", markdown)
        json.dumps(report)  # report stays JSON-serializable

    def test_tool_example_suite_runs_green_on_mock(self):
        example = (Path(__file__).resolve().parents[1]
                   / "examples" / "tool-suite.json")
        suite = load_suite(example)
        report = run_suite(suite, mock_caller, model="mock")
        self.assertEqual(report["overall_score"], 100.0)
        self.assertEqual(report["tool_call_pass_rate"], 1.0)


STREAM_CASE = {"id": "s", "prompt": "Capital?", "repeat": 1,
               "stream": True, "contains": ["Jakarta"]}


def sse_chunk(delta, finish=None, usage=None):
    chunk = {"choices": [{"delta": delta, "finish_reason": finish}]}
    if usage:
        chunk["usage"] = usage
    return f"data: {json.dumps(chunk)}\n\n".encode()


class FakeStream:
    """readline() source with a scripted clock and optional failure."""

    def __init__(self, lines, clock, step=0.1, fail_at=None, exc=None):
        # A real socket readline() splits on \n; mirror that.
        self.lines = [
            part for chunk in lines for part in chunk.splitlines(keepends=True)
        ]
        self.clock = clock
        self.step = step
        self.fail_at = fail_at
        self.exc = exc
        self.reads = 0

    def readline(self):
        if self.fail_at is not None and self.reads == self.fail_at:
            self.reads += 1
            self.clock[0] += self.step  # time passes before the failure
            raise self.exc
        self.reads += 1
        self.clock[0] += self.step
        return self.lines.pop(0) if self.lines else b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def stream_caller(lines, step=0.1, fail_at=None, exc=None,
                  timeout=60.0, stall_ms=None):
    clock = [1000.0]
    seen = {}

    def opener(request, timeout=None):
        seen["payload"] = json.loads(request.data.decode())
        seen["socket_timeout"] = timeout
        return FakeStream(lines, clock, step, fail_at, exc)

    caller = http_caller("https://x.test/v1", "m", "k", 0.0, timeout,
                         retries=0, opener=opener, clock=lambda: clock[0])
    case = dict(STREAM_CASE)
    if stall_ms:
        case["stall_timeout_ms"] = stall_ms
    return caller("Capital?", case), seen


class SseParserTests(unittest.TestCase):
    def test_comments_events_multiline_crlf_no_trailing_blank(self):
        lines = [b": ping\r\n", b"event: message\r\n", b"id: 7\r\n",
                 b"data: {\"a\":\r\n", b"data: 1}\r\n", b"\r\n",
                 b"data: [DONE]"]
        self.assertEqual(list(iter_sse_data(lines)), ['{"a":\n1}', "[DONE]"])

    def test_unknown_fields_ignored(self):
        lines = [b"retry: 100\n", b"foo: bar\n", b"data: x\n", b"\n"]
        self.assertEqual(list(iter_sse_data(lines)), ["x"])


class StreamHttpTests(unittest.TestCase):
    def test_complete_stream_metrics_and_payload(self):
        lines = [sse_chunk({"role": "assistant", "content": ""}),
                 sse_chunk({"reasoning_content": "thinking"}),
                 sse_chunk({"content": "  "}),
                 sse_chunk({"content": "Jakarta"}),
                 sse_chunk({"content": "!"}, finish="stop",
                           usage={"prompt_tokens": 3, "completion_tokens": 2,
                                  "total_tokens": 5}),
                 b"data: [DONE]\n\n"]
        result, seen = stream_caller(lines, step=0.1)
        self.assertTrue(seen["payload"]["stream"])
        self.assertEqual(result["text"], "  Jakarta!")
        metrics = result["stream"]
        self.assertEqual(metrics["termination"], "complete")
        self.assertTrue(metrics["completed"])
        # First token is the reasoning chunk; first visible is Jakarta.
        self.assertLess(metrics["ttft_ms"], metrics["first_visible_ms"])
        self.assertIsNotNone(metrics["inter_token_avg_ms"])
        self.assertIsNotNone(metrics["inter_token_min_ms"])
        self.assertEqual(result["usage"]["total_tokens"], 5)
        self.assertEqual(check_response(STREAM_CASE, result), [])

    def test_stream_http_4xx_is_app_not_model_blamed(self):
        def opener(request, timeout=None):
            raise http_error(401, "bad key")

        caller = http_caller("https://x.test/v1", "m", "k", 0.0, 60.0,
                             retries=0, opener=opener)
        result = caller("Capital?", dict(STREAM_CASE))
        self.assertEqual(result["stream"]["termination"], "app")
        failures, events = check_stream(STREAM_CASE, result)
        self.assertEqual(failures, [])
        self.assertTrue(any("app" in e for e in events))
        # Auth failure is the caller's config: attempt not failed.
        self.assertEqual(check_response(STREAM_CASE, result), [])

    def test_keepalive_pings_do_not_defeat_overall_timeout(self):
        # 100 ping lines at 0.1s each = 10s of keepalives, no data.
        # Overall timeout is 1s: must end as timeout, not hang or app.
        lines = [b": ping\n"] * 100
        result, _ = stream_caller(lines, step=0.1, timeout=1.0)
        self.assertEqual(result["stream"]["termination"], "timeout")

    def test_unexpected_termination_is_provider_and_partial(self):
        lines = [sse_chunk({"content": "Jak"})]
        result, _ = stream_caller(lines)
        metrics = result["stream"]
        self.assertEqual(metrics["termination"], "provider")
        self.assertTrue(metrics["partial"])
        failures, events = check_stream(STREAM_CASE, result)
        self.assertTrue(any("provider" in f for f in failures))
        self.assertEqual(events, [])
        self.assertTrue(check_response(STREAM_CASE, result))

    def test_error_chunk_is_provider(self):
        lines = [sse_chunk({"content": "Jak"}),
                 b'data: {"error": {"message": "overloaded"}}\n\n']
        result, _ = stream_caller(lines)
        self.assertEqual(result["stream"]["termination"], "provider")
        self.assertIn("overloaded", result["stream"]["detail"])

    def test_network_cut_not_blamed_on_model(self):
        lines = [sse_chunk({"content": "Jak"})]
        result, _ = stream_caller(lines, fail_at=2,
                                  exc=ConnectionResetError("reset by peer"))
        self.assertEqual(result["stream"]["termination"], "network")
        failures, events = check_stream(STREAM_CASE, result)
        self.assertEqual(failures, [])
        self.assertTrue(any("network" in e for e in events))
        # Partial text must not fail the contains check either.
        self.assertEqual(check_response(STREAM_CASE, result), [])

    def test_stalled_stream_blamed_on_model(self):
        lines = [sse_chunk({"content": "Jak"})]
        clock_step = 2.0  # each read jumps 2s; stall limit 1s
        result, seen = stream_caller(lines, step=clock_step, fail_at=2,
                                     exc=TimeoutError("timed out"),
                                     stall_ms=1000)
        # Header phase gets the overall timeout; stall is enforced
        # per-read inside _consume_stream, not by the opener.
        self.assertEqual(seen["socket_timeout"], 60.0)
        self.assertEqual(result["stream"]["termination"], "stalled")
        failures, _ = check_stream(STREAM_CASE, result)
        self.assertTrue(any("stalled" in f for f in failures))

    def test_overall_timeout_not_blamed(self):
        lines = [sse_chunk({"content": "Jak"})]
        result, _ = stream_caller(lines, step=30.0, fail_at=2,
                                  exc=TimeoutError("timed out"),
                                  timeout=10.0, stall_ms=60000)
        self.assertEqual(result["stream"]["termination"], "timeout")
        failures, events = check_stream(STREAM_CASE, result)
        self.assertEqual(failures, [])
        self.assertTrue(events)

    def test_unparseable_body_is_app(self):
        result, _ = stream_caller([b"data: not-json\n\n", b"data: {bad\n\n"])
        self.assertEqual(result["stream"]["termination"], "app")
        failures, events = check_stream(STREAM_CASE, result)
        self.assertEqual(failures, [])
        self.assertTrue(any("app" in e for e in events))

    def test_non_sse_body_is_app_and_incomplete_read_is_network(self):
        import http.client
        result, _ = stream_caller([b'{"error": "not sse"}\n'])
        self.assertEqual(result["stream"]["termination"], "app")
        lines = [sse_chunk({"content": "Jak"})]
        result, _ = stream_caller(
            lines, fail_at=2,
            exc=http.client.IncompleteRead(b"partial"))
        self.assertEqual(result["stream"]["termination"], "network")

    def test_streamed_tool_call_fragments(self):
        lines = [
            sse_chunk({"tool_calls": [{"index": 0, "function": {
                "name": "get_", "arguments": "{\"ci"}}]}),
            sse_chunk({"tool_calls": [{"index": 0, "function": {
                "name": "weather", "arguments": "ty\": \"Jakarta\"}"}}]},
                finish="tool_calls"),
            b"data: [DONE]\n\n",
        ]
        result, _ = stream_caller(lines)
        self.assertEqual(result["tool_calls"][0]["name"], "get_weather")
        self.assertEqual(json.loads(result["tool_calls"][0]["arguments"]),
                         {"city": "Jakarta"})
        self.assertEqual(result["finish_reason"], "tool_calls")

    def test_ttft_budget_uses_first_visible(self):
        case = dict(STREAM_CASE, max_ttft_ms=50)
        result = {"text": "Jakarta", "error": None, "tool_calls": [],
                  "latency_ms": 500.0, "finish_reason": "stop",
                  "stream": {"ttft_ms": 10.0, "first_visible_ms": 400.0,
                             "completed": True, "termination": "complete",
                             "partial": False, "detail": None, "chunks": 2}}
        failures, _ = check_stream(case, result)
        self.assertTrue(any("ttft" in f for f in failures))


class StreamMetricsTests(unittest.TestCase):
    def attempt(self, ttft, termination="complete", partial=False):
        return {"stream": {
            "ttft_ms": ttft, "first_visible_ms": ttft,
            "inter_token_avg_ms": 5.0, "inter_token_min_ms": 2.0,
            "chunks": 4, "completed": termination == "complete",
            "termination": termination, "partial": partial, "detail": None}}

    def test_summary_percentiles_and_p99_flag(self):
        summary = stream_summary([self.attempt(100.0), self.attempt(200.0),
                                  self.attempt(300.0, "network", True)])
        self.assertEqual(summary["ttft_ms_p50"], 200.0)
        self.assertFalse(summary["ttft_p99_reliable"])
        self.assertEqual(summary["completion_rate"], round(2 / 3, 4))
        self.assertEqual(summary["partial_count"], 1)
        self.assertEqual(summary["termination_counts"],
                         {"complete": 2, "network": 1})
        many = stream_summary([self.attempt(100.0)] * 20)
        self.assertTrue(many["ttft_p99_reliable"])

    def test_run_suite_stream_section_and_network_not_scored(self):
        good = {"text": "Jakarta", "error": None, "tool_calls": [],
                "latency_ms": 100.0, "usage": None, "finish_reason": "stop",
                "retries": 0, "stream": self.attempt(100.0)["stream"]}
        cut = dict(good, text="Jak", error="stream network: reset",
                   stream=self.attempt(100.0, "network", True)["stream"])
        results = iter([good, cut])
        suite = {"name": "t", "cases": [dict(STREAM_CASE, repeat=2)]}
        report = run_suite(suite, lambda p, c=None: next(results), model="m")
        self.assertEqual(report["stream"]["completion_rate"], 0.5)
        self.assertEqual(report["cases"][0]["success_rate"], 1.0)
        markdown = render_markdown(report)
        self.assertIn("Streaming: completion 50%", markdown)
        self.assertIn("p99 unreliable", markdown)
        self.assertIn("not counted against the model", markdown)
        json.dumps(report)

    def test_baseline_stream_delta_and_completion_regression(self):
        base = {"overall_score": 90.0, "cases": [],
                "stream": {"ttft_ms_p95": 200.0, "completion_rate": 1.0}}
        current = {"overall_score": 90.0, "cases": [],
                   "stream": {"ttft_ms_p95": 350.0, "completion_rate": 0.8}}
        comparison = compare_baseline(current, base, 5.0)
        self.assertEqual(comparison["stream_delta"]["ttft_ms_p95_delta"], 150.0)
        self.assertTrue(comparison["regressed"])  # completion -20pts

    def test_compare_markdown_stream_columns(self):
        suite = {"name": "t", "cases": [dict(STREAM_CASE)]}
        report = run_suite(suite, mock_caller, model="mock")
        markdown = render_compare_markdown([report, report])
        self.assertIn("TTFT p95", markdown)
        self.assertIn("Completion", markdown)


class StreamConfigAndMockTests(unittest.TestCase):
    def write_suite(self, cases):
        tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump({"name": "t", "cases": cases}, tmp)
        tmp.close()
        return tmp.name

    def test_stream_fields_require_stream_true(self):
        path = self.write_suite([{"prompt": "x", "max_ttft_ms": 100}])
        with self.assertRaises(ConfigError):
            load_suite(path)

    def test_stream_typo_key_rejected(self):
        path = self.write_suite([{"prompt": "x", "stream": True,
                                  "max_ttf_ms": 100}])
        with self.assertRaises(ConfigError):
            load_suite(path)

    def test_mock_streaming_and_example_suite(self):
        result = mock_caller("Capital of Indonesia?", STREAM_CASE)
        self.assertEqual(result["stream"]["termination"], "complete")
        example = (Path(__file__).resolve().parents[1]
                   / "examples" / "stream-suite.json")
        suite = load_suite(example)
        report = run_suite(suite, mock_caller, model="mock")
        self.assertEqual(report["overall_score"], 100.0)
        self.assertEqual(report["stream"]["completion_rate"], 1.0)



class AuditRegressionTests(unittest.TestCase):
    """Bugs proven by the 21 Dec 2026 adversarial audit."""

    def test_all_stream_events_score_zero_not_perfect(self):
        suite = {"name": "t", "cases": [
            {"id": "s", "prompt": "q", "repeat": 3, "stream": True,
             "contains": ["Jakarta"]}]}
        def caller(prompt, case=None):
            return {"text": "", "tool_calls": [], "latency_ms": 10,
                    "usage": None, "error": "HTTP 401 bad key",
                    "finish_reason": None, "retries": 0,
                    "stream": {"ttft_ms": None, "first_visible_ms": None,
                               "inter_token_avg_ms": None,
                               "inter_token_min_ms": None, "chunks": 0,
                               "completed": False, "termination": "app",
                               "partial": False, "detail": "HTTP 401"}}
        report = run_suite(suite, caller, "m")
        self.assertEqual(report["overall_score"], 0.0)
        self.assertEqual(report["cases"][0]["stream"]["completion_rate"], 0.0)

    def test_nan_and_inf_rejected_everywhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite_path = Path(tmp) / "suite.json"
            suite_path.write_text(
                '{"cases": [{"prompt": "q", "max_latency_ms": NaN}]}')
            with self.assertRaises(ConfigError):
                load_suite(suite_path)
            base_path = Path(tmp) / "base.json"
            base_path.write_text('{"overall_score": NaN, "cases": []}')
            with self.assertRaises(ConfigError):
                load_baseline(base_path)
        self.assertEqual(main(["run", "examples/suite.json", "--mock",
                               "--min-score", "nan"]), 2)
        self.assertEqual(main(["run", "examples/suite.json",
                               "--base-url", "notaurl"]), 2)

    def test_bad_utf8_body_is_attempt_error_not_crash(self):
        class Bad:
            def read(self):
                return b"\xff\xfe{}"
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        caller = http_caller("https://x.test/v1", "m", "k", 0.0, 5,
                             retries=0,
                             opener=lambda req, timeout=None: Bad())
        result = caller("q")
        self.assertIsNotNone(result["error"])

    def test_finish_reason_ends_stream_despite_trailing_pings(self):
        lines = [sse_chunk({"content": "Jakarta"}, finish="stop")] + \
            [b": ping\n"] * 50
        result, _ = stream_caller(lines, step=0.1, timeout=1.0)
        self.assertEqual(result["stream"]["termination"], "complete")
        self.assertEqual(result["text"], "Jakarta")

    def test_ping_only_clean_eof_is_provider(self):
        result, _ = stream_caller([b": ping\n", b": ping\n"])
        self.assertEqual(result["stream"]["termination"], "provider")

    def test_bom_does_not_eat_first_chunk(self):
        lines = [b"\xef\xbb\xbf" + sse_chunk({"content": "Jakarta"}),
                 b"data: [DONE]\n\n"]
        result, _ = stream_caller(lines)
        self.assertEqual(result["text"], "Jakarta")
        self.assertEqual(result["stream"]["termination"], "complete")

    def test_negative_usage_cannot_make_negative_cost(self):
        suite = {"name": "t", "cases": [{"id": "c", "prompt": "q"}]}
        def caller(prompt, case=None):
            return {"text": "ok", "latency_ms": 1, "error": None,
                    "usage": {"prompt_tokens": -2000000,
                              "completion_tokens": 100.0}}
        report = run_suite(suite, caller, "m", price_input=10.0,
                           price_output=10.0)
        self.assertEqual(report["prompt_tokens"], 0)
        self.assertEqual(report["completion_tokens"], 100)
        self.assertGreaterEqual(report["estimated_cost_usd"], 0)

    def test_tools_parameters_shape_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps({"cases": [{
                "prompt": "q",
                "tools": [{"type": "function", "function": {
                    "name": "f",
                    "parameters": {"properties": [],
                                   "required": "city"}}}]}]}))
            with self.assertRaises(ConfigError):
                load_suite(path)

    def test_inter_token_summary_weights_content_gaps(self):
        attempts = [
            {"stream": {"ttft_ms": 1, "first_visible_ms": 1,
                        "inter_token_avg_ms": 100.0,
                        "inter_token_min_ms": 100.0, "chunks": 101,
                        "content_chunks": 2, "completed": True,
                        "termination": "complete", "partial": False}},
            {"stream": {"ttft_ms": 1, "first_visible_ms": 1,
                        "inter_token_avg_ms": 0.0,
                        "inter_token_min_ms": 0.0, "chunks": 2,
                        "content_chunks": 2, "completed": True,
                        "termination": "complete", "partial": False}},
        ]
        self.assertEqual(stream_summary(attempts)["inter_token_avg_ms"], 50.0)

    def test_content_filter_fails_and_enum_bool_strict(self):
        result = {"text": "Jakarta", "error": None, "latency_ms": 1,
                  "finish_reason": "content_filter", "tool_calls": []}
        self.assertTrue(check_response({"contains": ["Jakarta"]}, result))
        schema = {"properties": {"n": {"enum": [1]}}}
        self.assertTrue(validate_json_schema({"n": True}, schema))
        self.assertEqual(validate_json_schema({"n": 1}, schema), [])



class AuditRound2RegressionTests(unittest.TestCase):
    def test_huge_int_and_deep_json_do_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(
                '{"cases": [{"prompt": "q", "max_latency_ms": 1'
                + "0" * 400 + "}]}")
            load_suite(path)  # huge int budget is valid, no crash
            path.write_text("[" * 10000 + "]" * 10000)
            with self.assertRaises(ConfigError):
                load_suite(path)
        result = {"text": "[" * 10000 + "]" * 10000, "error": None,
                  "latency_ms": 1, "finish_reason": "stop",
                  "tool_calls": []}
        self.assertTrue(check_response({"expect_json": True}, result))

    def test_base_url_and_min_score_validation(self):
        self.assertEqual(main(["run", "examples/suite.json",
                               "--base-url", "https://exa mple.com/v1"]), 2)
        self.assertEqual(main(["run", "examples/suite.json", "--mock",
                               "--min-score", "-5"]), 2)
        self.assertEqual(main(["run", "examples/suite.json", "--mock",
                               "--retries", "2000"]), 2)



class AuditRound3RegressionTests(unittest.TestCase):
    def test_repeat_cap_and_output_clobber_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps({"cases": [
                {"prompt": "q", "repeat": 100000}]}))
            with self.assertRaises(ConfigError):
                load_suite(path)
            path.write_text(json.dumps({"cases": [{"prompt": "q"}]}))
            self.assertEqual(
                main(["run", str(path), "--mock",
                      "--report", str(path)]), 2)
            self.assertIn("cases", path.read_text())

    def test_nan_usage_report_is_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "suite.json"
            suite.write_text(json.dumps({"cases": [{"prompt": "q"}]}))
            out = Path(tmp) / "out.json"
            self.assertEqual(main(["run", str(suite), "--mock",
                                   "--json", str(out)]), 0)
            json.loads(out.read_text(),
                       parse_constant=lambda c: (_ for _ in ()).throw(
                           ValueError(c)))



class AuditRound6RegressionTests(unittest.TestCase):
    def test_extra_tool_call_fails(self):
        case = {"tools": [
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "delete_file"}}],
            "expect_tool": "get_weather"}
        result = {"text": "", "error": None, "latency_ms": 1,
                  "finish_reason": "tool_calls",
                  "tool_calls": [
                      {"name": "get_weather", "arguments": "{}"},
                      {"name": "delete_file", "arguments": "{}"}]}
        failures = check_tool_calls(case, result)
        self.assertTrue(any("extra-tool" in f for f in failures))

    def test_consistency_identical_fast_and_schema_type_mismatch(self):
        self.assertEqual(consistency(["same answer"] * 1000), 1.0)
        schema = {"properties": {"n": {"pattern": "^a"}}}
        self.assertTrue(validate_json_schema({"n": 123}, schema))
        schema = {"properties": {"n": {"minimum": 10}}}
        self.assertTrue(validate_json_schema({"n": "high"}, schema))


class Read1StreamRegressionTests(unittest.TestCase):
    def test_real_read1_path(self):
        import io
        body = (
            'data: {"choices":[{"delta":{"content":"Jakarta"},'
            '"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        ).encode()
        response = io.BytesIO(body)
        response.headers = {}
        result = _consume_stream(response, 0.0, 5, 10000, lambda: 0.0, 0)
        self.assertEqual(result["text"], "Jakarta")
        self.assertEqual(result["stream"]["termination"], "complete")


class RetryDeadlineAndSchemaRegressionTests(unittest.TestCase):
    def test_stream_timeout_uses_per_attempt_deadline_after_retry(self):
        # First attempt + backoff ate 8s; the retry starts at t=8 with
        # a 10s per-attempt timeout (deadline t=18). A valid chunk at
        # t=11 is 3s into the retry and must not time out.
        class FakeResp:
            headers = {}

            def __init__(self, lines):
                self.lines = list(lines)

            def read1(self, n):
                return self.lines.pop(0) if self.lines else b""

        times = iter([8.0, 8.0, 11.0, 11.0, 11.0, 11.0, 11.0, 11.0])
        resp = FakeResp([
            b'data: {"choices":[{"delta":{"content":"halo"},'
            b'"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ])
        result = _consume_stream(
            resp, start=0.0, timeout=10.0, stall_ms=10000,
            clock=lambda: next(times, 11.0), retries=1,
            ttft_start=8.0, deadline=18.0,
        )
        self.assertEqual(result["stream"]["termination"], "complete")
        self.assertEqual(result["text"], "halo")
        self.assertIsNone(result["error"])

    def test_stream_still_times_out_past_attempt_deadline(self):
        class FakeResp:
            headers = {}

            def __init__(self, lines):
                self.lines = list(lines)

            def read1(self, n):
                return self.lines.pop(0) if self.lines else b""

        times = iter([8.0, 8.0, 19.0, 19.0, 19.0])
        resp = FakeResp([
            b'data: {"choices":[{"delta":{"content":"late"},'
            b'"finish_reason":"stop"}]}\n\n',
        ])
        result = _consume_stream(
            resp, start=0.0, timeout=10.0, stall_ms=10000,
            clock=lambda: next(times, 19.0), retries=1,
            ttft_start=8.0, deadline=18.0,
        )
        self.assertEqual(result["stream"]["termination"], "timeout")

    def _load_tool_suite(self, parameters):
        suite = {"cases": [{
            "id": "t", "prompt": "cuaca Jakarta?",
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "parameters": parameters}}],
            "expect_tool": "get_weather",
        }]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps(suite))
            return load_suite(path)

    def test_tool_parameters_validated_like_json_schema(self):
        bad = [
            {"type": "object", "properties": {"city": {"type": "str"}}},
            {"type": "object", "properties": {"days": {"type": "integerz"}}},
            {"type": "object",
             "properties": {"city": {"type": "string", "pattern": "["}}},
            {"type": "object",
             "properties": {"days": {"type": "integer",
                                     "minimum": 10, "maximum": 1}}},
            {"type": "object", "properties": {"city": {"type": "string"}},
             "required": ["city", "city"]},
            {"type": "object", "properties": {"city": {"type": "string"}},
             "required": ["city", "ghost"]},
            {"type": "object", "bogus_key": 1,
             "properties": {"city": {"type": "string"}}},
            {"type": "str", "properties": {"city": {"type": "string"}}},
            {"type": "object",
             "properties": {"city": {"type": "string", "enum": []}}},
            {"type": "object",
             "properties": {"city": {"type": "string", "bogus": 1}}},
        ]
        for parameters in bad:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ConfigError):
                    self._load_tool_suite(parameters)

    def test_tool_parameters_legit_schema_accepted(self):
        loaded = self._load_tool_suite({
            "type": "object",
            "description": "Weather lookup arguments.",
            "additionalProperties": False,
            "properties": {
                "city": {"type": "string", "description": "City name.",
                         "enum": ["Jakarta", "Bandung"]},
                "days": {"type": "integer", "minimum": 1, "maximum": 7},
            },
            "required": ["city"],
        })
        self.assertEqual(loaded["cases"][0]["expect_tool"], "get_weather")

    def test_provider_error_with_choices_is_not_a_success(self):
        body = {"error": {"message": "rate limited"},
                "choices": [{"message": {"content": "halo"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
        result = _success_result(0.0, body, 0, clock=lambda: 0.1)
        self.assertIn("rate limited", result["error"])
        self.assertEqual(result["text"], "")

    def test_null_provider_error_with_choices_still_succeeds(self):
        body = {"error": None,
                "choices": [{"message": {"content": "halo"},
                             "finish_reason": "stop"}]}
        result = _success_result(0.0, body, 0, clock=lambda: 0.1)
        self.assertIsNone(result["error"])
        self.assertEqual(result["text"], "halo")


if __name__ == "__main__":
    unittest.main()
