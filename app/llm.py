import json
import logging
from collections.abc import Iterable
from functools import cache
from typing import TypeVar

import httpx
from fastapi import HTTPException
from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from .prompts import (
    PAPER_PROMPT, REVIEW_PROMPT, SGR_PROMPT, abstract_fragments, input_block, paper_input, sgr_input,
)
from .schemas import (
    AnalyzeRequest,
    PaperAnalysis,
    PaperEvidence,
    RelevanceComparison,
    ReviewFinding,
    ReviewRequest,
    ReviewResponse,
    ReviewSelection,
    SearchHit,
    SGRPaperAnalysis,
    SGRSelection,
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    base_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:11434/v1")
    model: str = "qwen3:4b-instruct-2507-q4_K_M"
    api_key: SecretStr | None = None
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    seed: int = 42
    top_p: float = Field(default=1.0, gt=0, le=1)


class CompletionMessage(BaseModel):
    content: str | None
    refusal: str | None = None


class CompletionChoice(BaseModel):
    finish_reason: str
    message: CompletionMessage


class ChatCompletion(BaseModel):
    choices: list[CompletionChoice] = Field(min_length=1)


logger = logging.getLogger(__name__)
Analysis = TypeVar("Analysis", bound=BaseModel)


@cache
def response_format(name: str, schema: type[BaseModel]) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema.model_json_schema()},
    }


def llm_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


async def complete_analysis(
    request: AnalyzeRequest | ReviewRequest,
    client: httpx.AsyncClient,
    settings: Settings,
    *,
    prompt: str,
    source: str,
    schema: type[Analysis],
    schema_name: str,
) -> Analysis:
    try:
        response = await client.post(
            "chat/completions",
            json={
                "model": settings.model,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": source},
                ],
                "temperature": request.temperature,
                "seed": settings.seed,
                "top_p": settings.top_p,
                "max_tokens": 1024,
                "stream": False,
                "response_format": response_format(schema_name, schema),
            },
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise llm_error(504, "llm_timeout", "Время ожидания ответа модели истекло.") from exc
    except httpx.RequestError as exc:
        raise llm_error(503, "llm_unavailable", "Сервер модели недоступен.") from exc
    except httpx.HTTPStatusError as exc:
        logger.warning("LLM returned HTTP %s", exc.response.status_code)
        raise llm_error(502, "llm_http_error", "Сервер модели отклонил запрос.") from exc

    try:
        choice = ChatCompletion.model_validate_json(response.content).choices[0]
        if choice.finish_reason != "stop" or choice.message.refusal or not choice.message.content:
            raise ValueError("Нет завершённого ответа модели.")
        return schema.model_validate_json(choice.message.content)
    except ValueError as exc:
        raise llm_error(502, "invalid_llm_response", "Ответ модели не прошёл проверку схемы.") from exc


def verify_quotes(abstract: str, quotes: Iterable[str]) -> None:
    if any(quote not in abstract for quote in quotes):
        raise llm_error(502, "unverified_quote", "В аннотации отсутствует одна из цитат модели.")


async def analyze_abstract(request: AnalyzeRequest, client: httpx.AsyncClient, settings: Settings) -> PaperAnalysis:
    analysis = await complete_analysis(
        request, client, settings, prompt=PAPER_PROMPT, source=paper_input(request),
        schema=PaperAnalysis, schema_name="paper_analysis",
    )
    verify_quotes(request.abstract, (finding.quote for finding in analysis.findings))
    return analysis


async def analyze_abstract_sgr(request: AnalyzeRequest, client: httpx.AsyncClient, settings: Settings) -> SGRPaperAnalysis:
    fragments = abstract_fragments(request.abstract)
    selection = await complete_analysis(
        request, client, settings, prompt=SGR_PROMPT, source=sgr_input(request, fragments),
        schema=SGRSelection, schema_name="sgr_evidence_selection",
    )

    def quote(source_id: int) -> str:
        if source_id > len(fragments):
            raise llm_error(502, "unverified_quote", "Выбранный фрагмент отсутствует в аннотации.")
        return fragments[source_id - 1]

    evidence = selection.evidence
    return SGRPaperAnalysis(
        evidence=PaperEvidence(
            objective=quote(evidence.goal) if evidence.goal is not None else None,
            method=quote(evidence.method) if evidence.method is not None else None,
            findings=[quote(source_id) for source_id in evidence.results],
        ),
        question_match=RelevanceComparison(
            explanation=selection.question_match.explanation,
            quote=quote(selection.question_match.source_id),
        ),
        relevance=selection.relevance,
    )


async def review_papers(
    request: ReviewRequest, sources: list[SearchHit], client: httpx.AsyncClient, settings: Settings,
) -> ReviewResponse:
    if not sources:
        return ReviewResponse(sources=[], findings=[])

    fragments = {paper.doc_id: abstract_fragments(paper.abstract) for paper in sources}
    data = {
        "research_question": request.research_question,
        "sources": [
            {
                "doc_id": paper.doc_id,
                "title": paper.title,
                "fragments": [
                    {"fragment_id": number, "text": text}
                    for number, text in enumerate(fragments[paper.doc_id], 1)
                ],
            }
            for paper in sources
        ],
    }
    selection = await complete_analysis(
        request, client, settings, prompt=REVIEW_PROMPT,
        source=input_block(json.dumps(data, ensure_ascii=False)),
        schema=ReviewSelection, schema_name="review_evidence",
    )
    findings = []
    for item in selection.findings:
        parts = fragments.get(item.doc_id)
        if parts is None or item.fragment_id > len(parts):
            raise llm_error(502, "unverified_quote", "Работа или фрагмент отсутствует в выдаче.")
        findings.append(ReviewFinding(**item.model_dump(), quote=parts[item.fragment_id - 1]))
    return ReviewResponse(sources=sources, findings=findings)
