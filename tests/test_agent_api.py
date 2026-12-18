import json
import unittest
from functools import partial
from unittest.mock import patch

import httpx

from app.llm import Settings
from app.main import app


def call(name: str, **kwargs):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(kwargs)}}


class AgentAPITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.sent = []
        self.replies = []
        settings = Settings(_env_file=None, base_url="http://llm.test/v1", api_key=None)
        make_client = partial(httpx.AsyncClient, transport=httpx.MockTransport(self.respond))
        self.enterContext(patch("app.main.Settings", return_value=settings))
        self.enterContext(patch("app.main.AsyncClient", make_client))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app.test")
        )

    def respond(self, request):
        self.assertEqual(request.url.path, "/v1/chat/completions")
        self.sent.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            choice = {"message": {"content": reply}, "finish_reason": "stop"}
        else:
            calls = reply if isinstance(reply, list) else [reply]
            calls = [dict(item, id=f"call-{len(self.sent)}-{i}") for i, item in enumerate(calls)]
            choice = {"message": {"tool_calls": calls}, "finish_reason": "tool_calls"}
        return httpx.Response(200, json={"choices": [choice], "usage": {"total_tokens": 25}})

    async def run_task(self, task="Изучи A5", allow_save=False):
        result = await self.client.post("/agent/run", json={"task": task, "allow_save": allow_save})
        self.assertEqual(result.status_code, 200)
        return result.json()

    async def test_observation_guides_next_call(self):
        self.replies = [call("search_papers", query="испанских слов"),
                        call("read_paper", doc_id="D2"), "D2. На шесть слов больше."]
        data = await self.run_task("Какой эффект дали карточки для испанских слов?")
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["total_tokens"], 75)
        self.assertEqual([s["tool"] for s in data["steps"]], ["search_papers", "read_paper"])
        self.assertEqual(self.sent[0]["tool_choice"], "auto")
        self.assertEqual({t["function"]["name"] for t in self.sent[0]["tools"]},
                         {"search_papers", "read_paper", "compare_counts"})
        for tool in self.sent[0]["tools"]:
            self.assertTrue(tool["function"]["strict"])
            self.assertFalse(tool["function"]["parameters"]["additionalProperties"])
        for i in (1, 2):
            assistant, observation = self.sent[i]["messages"][-2:]
            self.assertEqual(observation["role"], "tool")
            self.assertEqual(observation["tool_call_id"], assistant["tool_calls"][0]["id"])
            self.assertEqual(json.loads(observation["content"]), data["steps"][i-1]["result"])

    async def test_human_decision_is_separate_and_single_use(self):
        for approve in (False, True):
            self.replies = [call("read_paper", doc_id="A5"), call("save_paper", doc_id="A5")]
            result = await self.run_task("Добавь A5", True)
            self.assertEqual(result["status"], "needs_confirmation")
            token = result["confirmation_token"]
            self.assertNotIn(token, json.dumps(result["steps"]))
            self.assertNotIn(token, json.dumps(self.sent))
            self.assertEqual((await self.client.get("/agent/reading-list")).json()["papers"], [])
            decision = {"token": token, "approve": approve}
            forged = await self.client.post("/agent/confirm", json=decision | {"doc_id": "B1"})
            self.assertEqual(forged.status_code, 422)
            saved = (await self.client.post("/agent/confirm", json=decision)).json()
            self.assertEqual(saved["status"], "saved" if approve else "declined")
            self.assertEqual((await self.client.post("/agent/confirm", json=decision)).status_code, 409)
            papers = (await self.client.get("/agent/reading-list")).json()["papers"]
            self.assertEqual([p["doc_id"] for p in papers], ["A5"] if approve else [])

    async def test_blocked_calls_do_not_write(self):
        for reply in [call("anything"), call("save_paper", doc_id="A5"), call("read_paper", doc_id=5),
                      call("read_paper", doc_id="B1"), call("compare_counts", first=1, second=2)]:
            self.replies = [reply]
            result = await self.run_task()
            self.assertEqual(result["status"], "blocked")
            self.assertIn("error", result["steps"][-1]["result"])
            self.assertIsNone(result["confirmation_token"])
        self.assertEqual((await self.client.get("/agent/reading-list")).json()["papers"], [])

    async def test_batch_cannot_trigger_write(self):
        self.replies = [[call("read_paper", doc_id="A5"), call("save_paper", doc_id="A5")]]
        result = await self.run_task("Добавь A5", True)
        self.assertEqual(result["status"], "blocked")
        self.assertIsNone(result["confirmation_token"])

    async def test_limits_and_repeat(self):
        self.replies = [call("search_papers", query="сон")] * 2
        self.assertEqual((await self.run_task("Найди данные о сне"))["status"], "blocked")
        self.replies = [call("search_papers", query=str(i)) for i in range(5)]
        result = await self.run_task("Найди статьи")
        self.assertEqual(result["model_calls"], 5)
        self.assertEqual(len(result["steps"]), 4)
        self.assertEqual(result["status"], "limit")

    async def test_explicit_code_and_text_imitation_require_a_real_call(self):
        self.replies = ["Нет данных.", call("read_paper", doc_id="A5"), "compare_counts(18, 14)",
                        call("compare_counts", first=18, second=14), "4"]
        result = await self.run_task("Какова разность через неделю в A5?")
        self.assertEqual([t["function"]["name"] for t in self.sent[0]["tools"]], ["read_paper"])
        self.assertEqual([s["tool"] for s in result["steps"]], ["read_paper", "compare_counts"])
        self.assertEqual(result["answer"], "4")
        self.assertEqual(result["model_calls"], 5)

    async def test_invalid_input_and_provider_response(self):
        for payload in ({"task": " "}, {"task": "test", "approve": True}, {"task": "test", "allow_save": 1}):
            self.assertEqual((await self.client.post("/agent/run", json=payload)).status_code, 422)
        self.assertFalse(self.sent)
        self.replies = [""]
        result = await self.client.post("/agent/run", json={"task": "проверка"})
        self.assertEqual(result.status_code, 502)
        self.assertEqual(result.json()["detail"]["code"], "invalid_llm_response")

    async def test_requested_difference_needs_the_calculator_after_reading(self):
        self.replies = [call("read_paper", doc_id="A5"), "6", call("compare_counts", first=18, second=14), "6"]
        result = await self.run_task("Вычисли разность по A5 через неделю.")
        self.assertEqual([t["function"]["name"] for t in self.sent[1]["tools"]], ["compare_counts"])
        self.assertEqual(result["answer"], "Разность составляет 4.")
        self.assertEqual(result["model_calls"], 4)
