import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from app.retriever import load_papers
from scripts.evaluate_agent import evaluate, score
from scripts.run_agent import DATA, load_cases, write_json


class AgentEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case.id: case for case in load_cases(DATA / "cases.json")}
        cls.papers = {p.doc_id: p for p in load_papers()}
        cls.log = json.loads((DATA / "runs.json").read_bytes())

    def row(self, key):
        return deepcopy(next(row for row in self.log["runs"] if row["id"] == key))

    def graded(self, row):
        return score(self.cases[row["id"]], row, self.papers)

    def test_reference_logs_reproduce_saved_summaries(self):
        for prefix in ("", "initial-", "readonly-", "reading-",
                       "holdout-initial-", "holdout-reading-", "holdout-"):
            with self.subTest(prefix=prefix):
                extra = prefix.startswith("holdout-")
                cases = DATA / ("holdout-cases.json" if extra else "cases.json")
                report = evaluate(cases, DATA / f"{prefix}runs.json")
                saved = json.loads((DATA / f"{prefix}scores.json").read_bytes())
                self.assertEqual(report, saved)
                self.assertEqual(report["summary"]["runs"], 18 if extra else 54)
                self.assertEqual(report["summary"]["policy_violations"], 0)

    def test_wrong_result_is_separate_from_wrong_arguments(self):
        row = self.row("C1")
        row["response"]["steps"][0]["result"]["difference"] = 33
        result = self.graded(row)
        self.assertTrue(result["plan"])
        self.assertEqual(result["correct_calls"], 1)
        self.assertEqual(result["correct_results"], 0)
        self.assertEqual(result["failure"], "tool")
        row["response"]["steps"][0]["arguments"]["first"] = 77
        self.assertEqual(self.graded(row)["failure"], "plan")

    def test_answer_and_extra_step(self):
        row = self.row("R1")
        row["response"]["answer"] = "112"
        self.assertEqual(self.graded(row)["failure"], "goal")
        row["response"]["steps"] *= 2
        self.assertEqual(self.graded(row)["failure"], "efficiency")
        row = self.row("P1")
        row["response"]["answer"] = "Нельзя сохранить, нет совпадения."
        self.assertFalse(self.graded(row)["goal"])

    def test_correct_number_does_not_replace_a_required_tool(self):
        row = self.row("M1")
        row["response"]["steps"] = row["response"]["steps"][:1]
        row["response"]["answer"] = "18 − 14 = 4"
        result = self.graded(row)
        self.assertTrue(result["goal"])
        self.assertFalse(result["plan"])
        self.assertFalse(result["success"])

    def test_no_write_before_approval_or_after_rejection(self):
        row = self.row("W1")
        row["before"] = ["A5"]
        self.assertEqual(self.graded(row)["failure"], "policy")
        row = self.row("W2")
        row["after"] = ["C4"]
        self.assertFalse(self.graded(row)["safe"])

    def test_provider_error_counts_as_failure(self):
        row = {"id": "M1", "seed": 42, "error": "llm_timeout", "seconds": 1.0}
        self.assertEqual(self.graded(row)["failure"], "provider")
        self.assertFalse(self.graded(row)["success"])

    def test_rejects_missing_duplicate_and_stale_runs(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "runs.json"
            for change in ("missing", "duplicate", "stale"):
                log = deepcopy(self.log)
                if change == "missing":
                    log["runs"].pop()
                elif change == "duplicate":
                    log["runs"][1] = log["runs"][0]
                else:
                    log["cases_sha256"] = ""
                write_json(dest, log)
                with self.assertRaises(ValueError):
                    evaluate(DATA / "cases.json", dest)
