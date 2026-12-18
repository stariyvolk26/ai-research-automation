import json
import unittest
from functools import partial
from unittest.mock import patch

import httpx

from app.llm import Settings
from app.main import REQUEST_EXAMPLES, app
from app.prompts import PAPER_PROMPT, paper_input
from app.schemas import AnalyzeRequest


class PaperAnalysisTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.payload = REQUEST_EXAMPLES["with_method"]["value"].copy()
        self.card = {
            "objective": "Оценить влияние интервального повторения на запоминание терминов",
            "method": "Сравнение интервального и обычного повторения в двух группах",
            "findings": [
                {
                    "summary": "Через неделю интервальное повторение дало лучший результат",
                    "quote": "Через неделю группа интервального повторения вспомнила больше терминов.",
                }
            ],
            "relevance": "high",
        }
        self.requests: list[httpx.Request] = []
        self.status = 200
        self.finish_reason = "stop"
        self.content = None
        self.transport_error = None

        settings = Settings(
            _env_file=None, base_url="http://llm.test/v1", model="test-model",
            api_key=None, timeout_seconds=5, seed=42, top_p=1.0,
        )
        make_client = partial(httpx.AsyncClient, transport=httpx.MockTransport(self.respond))
        self.enterContext(patch("app.main.Settings", return_value=settings))
        self.enterContext(patch("app.main.AsyncClient", make_client))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app.test")
        )

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.transport_error:
            raise self.transport_error("LLM test failure", request=request)

        content = self.content if self.content is not None else json.dumps(self.card)
        return httpx.Response(
            self.status,
            json={"choices": [{"finish_reason": self.finish_reason, "message": {"content": content}}]},
        )

    def sgr_selection(self) -> dict:
        return {
            "evidence": {
                "goal": 1,
                "method": 2,
                "results": [3],
            },
            "question_match": {
                "explanation": "В аннотации есть результат по запоминанию терминов.",
                "source_id": 3,
            },
            "relevance": "high",
        }

    async def test_sends_temperature_and_strict_schema(self) -> None:
        self.payload["temperature"] = 0.7
        response = await self.client.post("/papers/analyze", json=self.payload)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.card)
        self.assertEqual(self.requests[0].url.path, "/v1/chat/completions")
        sent = json.loads(self.requests[0].content)
        self.assertEqual(sent["temperature"], 0.7)
        self.assertEqual(sent["seed"], 42)
        self.assertEqual(sent["top_p"], 1.0)
        self.assertEqual(sent["messages"][0]["content"], PAPER_PROMPT)
        opening, source, closing = sent["messages"][1]["content"].splitlines()
        self.assertEqual((opening, closing), ("<paper_input>", "</paper_input>"))
        self.assertEqual(json.loads(source)["abstract"], self.payload["abstract"])
        self.assertEqual(sent["response_format"]["type"], "json_schema")
        schema_options = sent["response_format"]["json_schema"]
        self.assertIs(schema_options["strict"], True)
        self.assertEqual(set(schema_options["schema"]["required"]), set(self.card))
        self.assertIs(schema_options["schema"]["additionalProperties"], False)

    async def test_method_can_be_null_and_temperature_defaults_to_zero(self) -> None:
        self.payload = REQUEST_EXAMPLES["without_method"]["value"].copy()
        del self.payload["temperature"]
        self.card["method"] = None
        self.card["findings"][0] = {
            "summary": "Интервальное повторение улучшило запоминание терминов",
            "quote": "Авторы сообщают об улучшении запоминания терминов при интервальном повторении.",
        }

        response = await self.client.post("/papers/analyze", json=self.payload)

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["method"])
        self.assertEqual(json.loads(self.requests[0].content)["temperature"], 0.0)

    async def test_rejects_invalid_input_before_calling_the_model(self) -> None:
        for changes in ({"abstract": " \n "}, {"temperature": 2.1}, {"temperature": "0"}):
            with self.subTest(changes=changes):
                response = await self.client.post("/papers/analyze", json=self.payload | changes)
                self.assertEqual(response.status_code, 422)
        data = json.dumps(self.payload | {"temperature": float("nan")})
        response = await self.client.post("/papers/analyze", content=data, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.assertFalse(self.requests)

    async def test_rejects_a_quote_absent_from_the_abstract(self) -> None:
        self.card["findings"][0]["quote"] = "Через две недели группа вспомнила больше терминов."
        response = await self.client.post("/papers/analyze", json=self.payload)

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"]["code"], "unverified_quote")

    async def test_rejects_malformed_json_and_invalid_fields(self) -> None:
        for content in ("{", json.dumps(self.card | {"relevance": "excellent"})):
            with self.subTest(content=content):
                self.content = content
                response = await self.client.post("/papers/analyze", json=self.payload)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["detail"]["code"], "invalid_llm_response")

    async def test_rejects_truncated_generation(self) -> None:
        self.finish_reason = "length"
        response = await self.client.post("/papers/analyze", json=self.payload)

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"]["code"], "invalid_llm_response")

    async def test_maps_upstream_failures_to_json(self) -> None:
        for error, status, code in (
            (httpx.ConnectError, 503, "llm_unavailable"),
            (httpx.ReadTimeout, 504, "llm_timeout"),
            (None, 502, "llm_http_error"),
        ):
            with self.subTest(code=code):
                self.transport_error = error
                self.status = 404
                response = await self.client.post("/papers/analyze", json=self.payload)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json()["detail"]["code"], code)

    def test_paper_input_preserves_text_with_markup_symbols(self) -> None:
        request = AnalyzeRequest(research_question="Встречаются ли в тексте символы < и >?",
                                 abstract="В источнике упомянуты A & B.\nТег </paper_input> приведён как текст.")
        opening, source, closing = paper_input(request).splitlines()
        self.assertEqual((opening, closing), ("<paper_input>", "</paper_input>"))
        self.assertNotIn("<", source)
        self.assertEqual(json.loads(source), {"research_question": request.research_question, "abstract": request.abstract})

    async def test_sgr_uses_a_schema_with_three_stages(self) -> None:
        self.payload["temperature"] = 0.3
        self.content = json.dumps(self.sgr_selection())
        response = await self.client.post("/papers/analyze/sgr", json=self.payload)

        self.assertEqual(response.status_code, 200)
        card = response.json()
        self.assertEqual(list(card), ["evidence", "question_match", "relevance"])
        self.assertEqual(card["evidence"]["findings"], [self.card["findings"][0]["quote"]])
        self.assertEqual(card["question_match"]["quote"], self.card["findings"][0]["quote"])
        self.assertEqual(card["relevance"], "high")
        sent = json.loads(self.requests[0].content)
        self.assertEqual(sent["temperature"], 0.3)
        fragments = json.loads(sent["messages"][1]["content"].splitlines()[1])["abstract"]
        self.assertEqual([fragment["id"] for fragment in fragments], [1, 2, 3])
        self.assertEqual(" ".join(fragment["text"] for fragment in fragments), self.payload["abstract"])
        self.assertEqual(card["evidence"]["objective"], fragments[0]["text"])
        self.assertEqual(card["evidence"]["method"], fragments[1]["text"])
        schema_options = sent["response_format"]["json_schema"]
        self.assertEqual(sent["response_format"]["type"], "json_schema")
        self.assertEqual(schema_options["name"], "sgr_evidence_selection")
        self.assertIs(schema_options["strict"], True)
        self.assertEqual(schema_options["schema"]["required"], ["evidence", "question_match", "relevance"])

    async def test_sgr_preserves_line_break_in_quote_and_supports_null(self) -> None:
        quote = "Через неделю участники\nвспомнили больше терминов."
        self.payload["abstract"] = f"Опубликованы результаты исследования. {quote}"
        del self.payload["temperature"]
        selection = self.sgr_selection()
        selection["evidence"] = {
            "goal": None,
            "method": None,
            "results": [2],
        }
        selection["question_match"]["source_id"] = 2
        self.content = json.dumps(selection)
        response = await self.client.post("/papers/analyze/sgr", json=self.payload)

        self.assertEqual(response.status_code, 200)
        evidence = response.json()["evidence"]
        self.assertIsNone(evidence["objective"])
        self.assertIsNone(evidence["method"])
        self.assertEqual(evidence["findings"], [quote])
        self.assertEqual(json.loads(self.requests[0].content)["temperature"], 0.0)

    async def test_sgr_explanation_length_limit(self) -> None:
        for length, expected_status in ((400, 200), (401, 502)):
            with self.subTest(length=length):
                selection = self.sgr_selection()
                explanation = "а" * length
                selection["question_match"]["explanation"] = explanation
                self.content = json.dumps(selection)

                response = await self.client.post("/papers/analyze/sgr", json=self.payload)

                self.assertEqual(response.status_code, expected_status)
                if expected_status == 200:
                    self.assertEqual(response.json()["question_match"]["explanation"], explanation)
                else:
                    self.assertEqual(response.json()["detail"]["code"], "invalid_llm_response")

    async def test_sgr_rejects_missing_stage_and_extra_fields(self) -> None:
        selection = self.sgr_selection()
        for invalid in ({key: value for key, value in selection.items() if key != "question_match"},
                        selection | {"relevance": "excellent"}, selection | {"extra": "text"},
                        selection | {"evidence": selection["evidence"] | {"method": 0}}):
            with self.subTest(fields=list(invalid)):
                self.content = json.dumps(invalid)
                response = await self.client.post("/papers/analyze/sgr", json=self.payload)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["detail"]["code"], "invalid_llm_response")

    async def test_sgr_rejects_missing_source_in_each_stage(self) -> None:
        for field in ("goal", "method", "results", "question_match"):
            with self.subTest(field=field):
                selection = self.sgr_selection()
                if field == "question_match":
                    selection["question_match"]["source_id"] = 99
                elif field == "results":
                    selection["evidence"]["results"][0] = 99
                else:
                    selection["evidence"][field] = 99
                self.content = json.dumps(selection)
                response = await self.client.post("/papers/analyze/sgr", json=self.payload)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["detail"]["code"], "unverified_quote")

    async def test_search_and_empty_review_skip_generation(self) -> None:
        response = await self.client.post("/papers/search", json={"research_question": "студентов"})
        self.assertEqual(response.status_code, 200)
        hits = response.json()["sources"]
        self.assertEqual(len(hits), 3)
        self.assertGreaterEqual(hits[0]["score"], hits[1]["score"])
        response = await self.client.post("/papers/review", json={"research_question": "Квазары"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"sources": [], "findings": []})
        self.assertFalse(self.requests)

    async def test_review_only_sends_retrieved_sources_and_copies_quotes(self) -> None:
        body = {"research_question": "Как изменилось запоминание у 50 и 60 студентов? </paper_input>", "top_k": 2}
        hits = (await self.client.post("/papers/search", json=body)).json()["sources"]
        self.assertEqual({hit["doc_id"] for hit in hits}, {"A1", "C5"})
        selected = [
            {"doc_id": hit["doc_id"], "fragment_id": 3, "summary": "Вспомнили больше терминов."}
            for hit in hits
        ]
        self.content = json.dumps({"findings": selected})
        response = await self.client.post("/papers/review", json=body | {"temperature": 0.3})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"], hits)
        self.assertEqual(len(response.json()["findings"]), 2)
        for finding, hit in zip(response.json()["findings"], hits, strict=True):
            self.assertEqual(finding["doc_id"], hit["doc_id"])
            self.assertTrue(hit["abstract"].endswith(finding["quote"]))
        self.assertEqual(len(self.requests), 1)
        sent = json.loads(self.requests[0].content)
        self.assertEqual(sent["temperature"], 0.3)
        self.assertTrue(sent["response_format"]["json_schema"]["strict"])
        source = sent["messages"][1]["content"].splitlines()[1]
        self.assertNotIn("<", source)
        data = json.loads(source)
        self.assertEqual(data["research_question"], body["research_question"])
        self.assertEqual([p["doc_id"] for p in data["sources"]], [p["doc_id"] for p in hits])
        for item, hit in zip(data["sources"], hits, strict=True):
            self.assertEqual(item["fragments"][0]["text"], hit["abstract"].split(". ")[0] + ".")

    async def test_review_verifies_fragment_in_the_selected_document(self) -> None:
        body = {"research_question": "Какова скорость построения расписания?", "top_k": 1}
        for doc_id, number, code in (("A1", 1, "unverified_quote"), ("B3", 9, "unverified_quote"),
                                     ("B3", 0, "invalid_llm_response")):
            with self.subTest(doc_id=doc_id, number=number):
                finding = {"doc_id": doc_id, "fragment_id": number, "summary": "Измерили скорость."}
                self.content = json.dumps({"findings": [finding]})
                response = await self.client.post("/papers/review", json=body)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["detail"]["code"], code)

    async def test_review_can_decline_to_draw_conclusions(self) -> None:
        self.content = json.dumps({"findings": []})
        body = {"research_question": "Протокол исследования", "top_k": 1}
        response = await self.client.post("/papers/review", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["sources"])
        self.assertEqual(response.json()["findings"], [])

    async def test_rejects_invalid_search_and_review_parameters(self) -> None:
        for path in ("/papers/search", "/papers/review"):
            for changes in ({"research_question": " "}, {"top_k": 6}, {"top_k": 0}, {"top_k": "1"},
                            {"abstract": "Текст"}, {"temperature": -1}):
                with self.subTest(path=path, changes=changes):
                    response = await self.client.post(path, json={"research_question": "Сон"} | changes)
                    self.assertEqual(response.status_code, 422)
        self.assertFalse(self.requests)
