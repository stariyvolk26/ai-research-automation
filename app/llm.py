import logging

import httpx
from fastapi import HTTPException
from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from .prompts import PAPER_PROMPT, paper_input
from .schemas import AnalyzeRequest, PaperAnalysis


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


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "paper_analysis",
        "strict": True,
        "schema": PaperAnalysis.model_json_schema(),
    },
}

logger = logging.getLogger(__name__)


def llm_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


async def analyze_abstract(
    request: AnalyzeRequest, client: httpx.AsyncClient, settings: Settings
) -> PaperAnalysis:
    source = paper_input(request)
    try:
        response = await client.post(
            "chat/completions",
            json={
                "model": settings.model,
                "messages": [
                    {"role": "system", "content": PAPER_PROMPT},
                    {"role": "user", "content": source},
                ],
                "temperature": request.temperature,
                "seed": settings.seed,
                "top_p": settings.top_p,
                "max_tokens": 1024,
                "stream": False,
                "response_format": RESPONSE_FORMAT,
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
        analysis = PaperAnalysis.model_validate_json(choice.message.content)
    except ValueError as exc:
        raise llm_error(502, "invalid_llm_response", "Ответ модели не прошёл проверку схемы.") from exc

    if any(finding.quote not in request.abstract for finding in analysis.findings):
        raise llm_error(502, "unverified_quote", "В аннотации отсутствует одна из цитат модели.")

    return analysis
