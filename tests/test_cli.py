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
    check_response,
    compare_baseline,
    consistency,
    http_caller,
    load_baseline,
    load_suite,
    main,
    mock_caller,
    percentile,
    render_markdown,
    run_suite,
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
            baseline.write_text(json.dumps(
                {"overall_score": 110.0,
                 "cases": [{"id": "cap", "score": 110.0}]}),
                encoding="utf-8")
            self.assertEqual(
                main(["run", suite, "--mock", "--baseline", str(baseline)]), 1)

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


if __name__ == "__main__":
    unittest.main()
