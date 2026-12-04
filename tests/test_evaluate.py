import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from scripts.evaluate import load_requests, run_evaluation


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.dataset = directory / "dataset.json"
        self.output = directory / "reports" / "iteration.csv"
        self.url = "http://api.test/papers/analyze"

    def test_records_every_request_in_order_including_failures(self) -> None:
        requests = [{"research_question": f"Вопрос {index}", "abstract": "Аннотация"} for index in range(4)]
        examples = [{"request": request, "runs": {"previous": "старый ответ"}} for request in requests]
        self.dataset.write_text(json.dumps({"cases": examples}), encoding="utf-8")
        sent = []

        def respond(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), self.url)
            sent.append(json.loads(request.content))
            match len(sent):
                case 1:
                    return httpx.Response(200, json={"relevance": "high"})
                case 2:
                    return httpx.Response(502, json={"detail": {"code": "unverified_quote"}})
                case 3:
                    raise httpx.ReadTimeout("Истекло время ожидания", request=request)
            return httpx.Response(503, text="Сервис временно недоступен")

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            count = run_evaluation(self.dataset, self.output, self.url, client)

        with self.output.open(encoding="utf-8-sig", newline="") as report:
            reader = csv.DictReader(report)
            self.assertEqual(reader.fieldnames, ["запрос", "результат"])
            rows = list(reader)
        self.assertEqual(count, len(requests))
        self.assertEqual(sent, requests)
        self.assertEqual([json.loads(row["запрос"]) for row in rows], requests)
        results = [json.loads(row["результат"]) for row in rows]
        self.assertEqual(results, [
            {"status_code": 200, "body": {"relevance": "high"}},
            {"status_code": 502, "body": {"detail": {"code": "unverified_quote"}}},
            {"status_code": None, "error": "ReadTimeout", "message": "Истекло время ожидания"},
            {"status_code": 503, "body": "Сервис временно недоступен"},
        ])

    def test_rejects_malformed_dataset_before_replacing_previous_report(self) -> None:
        self.dataset.write_text('{"cases": [{"request": {}}, {}]}', encoding="utf-8")
        self.output.parent.mkdir()
        self.output.write_text("Предыдущая сводка", encoding="utf-8")

        def respond(_: httpx.Request) -> httpx.Response:
            self.fail("Запрос отправлен до проверки набора.")

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            with self.assertRaisesRegex(ValueError, "Пример 2"):
                run_evaluation(self.dataset, self.output, self.url, client)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "Предыдущая сводка")

    def test_accepts_a_list_of_request_bodies(self) -> None:
        request = {"research_question": "Как устроено интервальное повторение?", "abstract": "Текст"}
        self.dataset.write_text(json.dumps([request], ensure_ascii=False), encoding="utf-8-sig")
        self.assertEqual([json.loads(body) for body in load_requests(self.dataset)], [request])
