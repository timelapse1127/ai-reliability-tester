import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_reliability_tester.cli import (  # noqa: E402
    ConfigError,
    check_response,
    consistency,
    load_suite,
    main,
    mock_caller,
    run_suite,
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


if __name__ == "__main__":
    unittest.main()
