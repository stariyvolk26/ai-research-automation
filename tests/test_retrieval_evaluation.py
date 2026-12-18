import json
import math
import unittest

from pydantic import TypeAdapter, ValidationError

from app.retriever import load_papers
from app.schemas import Paper
from scripts.evaluate_retriever import DATA_DIR, Qrel, Query, evaluate, judgments, metrics


class RetrievalMetricsTests(unittest.TestCase):
    def test_partial_match_and_first_direct_answer(self) -> None:
        result = metrics(["related", "direct", "other"], {"related": 1, "direct": 2, "missed": 2}, 3)
        self.assertEqual(result["hit"], 1)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["precision"], 1 / 3)
        self.assertEqual(result["mrr"], 0.5)
        expected = (1 + 2 / math.log2(3)) / (2 + 2 / math.log2(3) + 1 / math.log2(4))
        self.assertAlmostEqual(result["ndcg"], expected)

    def test_cutoff_empty_and_short_results(self) -> None:
        self.assertFalse(any(metrics(["wrong", "right"], {"right": 2}, 1).values()))
        self.assertFalse(any(metrics([], {"right": 2}, 3).values()))
        result = metrics(["right"], {"right": 2}, 3)
        self.assertEqual(result["precision"], 1 / 3)
        self.assertEqual(result["ndcg"], 1)
        self.assertEqual(result["mrr"], 1)

    def test_macro_average_and_unanswerable_questions(self) -> None:
        papers = [Paper(doc_id=name, title=name, abstract="Текст") for name in ("сон", "тест")]
        queries = [
            Query(query_id="a", scenario="topic", text="сон"),
            Query(query_id="b", scenario="specific", text="тест"),
            Query(query_id="c", scenario="absent", text="ветер"),
            Query(query_id="d", scenario="absent", text="тест на внимательность"),
        ]
        qrels = [Qrel(query_id=q, corpus_id=d, score=2) for q, d in (("a", "сон"), ("a", "тест"), ("b", "тест"))]
        summary = evaluate(papers, queries, qrels)["summary"]
        self.assertEqual(summary["answerable"]["queries"], 2)
        self.assertEqual(summary["answerable"]["3"]["recall"], 0.75)
        self.assertEqual(summary["scenarios"]["topic"]["1"]["recall"], 0.5)
        self.assertEqual(summary["absent"], {"queries": 2, "correct_empty": 1, "empty_rate": 0.5})

    def test_input_validation(self) -> None:
        paper = Paper(doc_id="a", title="Название", abstract="Текст")
        query = Query(query_id="s", scenario="specific", text="Вопрос")
        label = Qrel(query_id="s", corpus_id="a", score=2)
        for questions, labels in (
            ([query, query], [label]),
            ([query], []),
            ([query], [label, label]),
            ([query], [label.model_copy(update={"corpus_id": "missing"})]),
            ([query], [label.model_copy(update={"query_id": "missing"})]),
            ([query], [label.model_copy(update={"score": 1})]),
            ([query.model_copy(update={"scenario": "absent"})], [label]),
        ):
            with self.subTest(questions=questions, labels=labels), self.assertRaises(ValueError):
                judgments(questions, labels, [paper])
        with self.assertRaises(ValidationError):
            Qrel(query_id="s", corpus_id="a", score=3)

    def test_stored_run_matches_the_application_retriever(self) -> None:
        queries = TypeAdapter(list[Query]).validate_json((DATA_DIR / "queries.json").read_bytes())
        qrels = TypeAdapter(list[Qrel]).validate_json((DATA_DIR / "qrels.json").read_bytes())
        expected = json.loads((DATA_DIR / "results.json").read_bytes())
        self.assertEqual(evaluate(load_papers(), queries, qrels), expected)
