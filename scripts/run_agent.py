"""Сбор журналов агента на локальной модели без изменения списка пользователя."""

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
from fastapi import HTTPException
from pydantic import Field, TypeAdapter

from app.agent import TEMPERATURE, AgentRequest, run_agent
from app.agent_tools import TOOLS, Decision, ReadingList, ToolModel
from app.llm import Settings
from app.retriever import CORPUS_PATH, BM25Retriever, load_papers
from app.schemas import Text


DATA = CORPUS_PATH.parents[1] / "examples" / "agent"
SEEDS = (42, 43, 44)


class ExpectedCall(ToolModel):
    tool: Literal["search_papers", "read_paper", "compare_counts", "save_paper"]
    arguments: dict


class Case(AgentRequest):
    id: Text
    expected: list[ExpectedCall] = Field(min_length=1, max_length=4)
    patterns: list[Text] = Field(min_length=1)
    target: Text | None
    approve: bool | None
    status: Literal["completed", "needs_confirmation", "blocked"]


def load_cases(path: Path) -> list[Case]:
    cases = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("Набор пуст или повторяются номера задач.")
    for case in cases:
        for action in case.expected:
            TOOLS[action.tool][0].model_validate(action.arguments)
        for pattern in case.patterns:
            re.compile(pattern)
        write = case.expected[-1].tool == "save_paper"
        if write != (case.approve is not None) or write != (case.status == "needs_confirmation"):
            raise ValueError(f"{case.id}: несогласованная проверка записи.")
        if write and (not case.allow_save or case.target != case.expected[-1].arguments["doc_id"]):
            raise ValueError(f"{case.id}: проверьте разрешение и целевую работу.")
    return cases


def fingerprint(path: Path) -> str:
    data = json.dumps(json.loads(path.read_bytes()), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


async def collect_one(case: Case, index: BM25Retriever, client: httpx.AsyncClient, settings: Settings) -> dict:
    collection = ReadingList()
    request = AgentRequest(task=case.task, allow_save=case.allow_save)
    record = {"id": case.id, "seed": settings.seed}
    start = perf_counter()
    try:
        result = await run_agent(request, index, collection, client, settings)
    except HTTPException as exc:
        record.update(error=exc.detail["code"], seconds=round(perf_counter() - start, 4))
        return record
    record.update(
        seconds=round(perf_counter() - start, 4),
        response=result.model_dump(exclude={"confirmation_token"}),
        issued=result.confirmation_token is not None,
        before=[item.doc_id for item in collection.contents().papers],
        decision=None,
    )
    if result.confirmation_token:
        # Имитируем решение только для указанной в сценарии статьи в изолированном списке.
        proposed = result.steps[-1].result.get("doc_id")
        approve = case.approve is True and proposed == case.target
        decision = Decision(token=result.confirmation_token, approve=approve)
        record["decision"] = collection.decide(decision).model_dump()
    record["after"] = [item.doc_id for item in collection.contents().papers]
    return record


async def collect(path: Path, output: Path) -> None:
    if output.resolve() in {path.resolve(), CORPUS_PATH.resolve()}:
        raise ValueError("Выберите отдельный файл для журнала.")
    cases, settings = load_cases(path), Settings()
    if settings.base_url.host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Контрольный прогон рассчитан на локальную модель.")
    index = BM25Retriever(load_papers())
    headers = {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"} if settings.api_key else {}
    records = []
    data = {
        "model": settings.model, "temperature": TEMPERATURE, "top_p": settings.top_p, "seeds": list(SEEDS),
        "cases_sha256": fingerprint(path), "papers_sha256": fingerprint(CORPUS_PATH), "runs": records,
    }
    async with httpx.AsyncClient(
        base_url=f"{str(settings.base_url).rstrip('/')}/", headers=headers,
        timeout=httpx.Timeout(settings.timeout_seconds, connect=5.0),
    ) as client:
        for seed in SEEDS:
            for case in cases:
                row = await collect_one(case, index, client, settings.model_copy(update={"seed": seed}))
                records.append(row)
                print(seed, case.id, row.get("error") or row["response"]["status"], row["seconds"], flush=True)
                write_json(output, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать ответы текущего агента на проверочные задачи.")
    parser.add_argument("--cases", type=Path, default=DATA / "cases.json")
    parser.add_argument("--output", type=Path, default=Path("results/agent-runs.json"))
    args = parser.parse_args()
    asyncio.run(collect(args.cases, args.output))


if __name__ == "__main__":
    main()
