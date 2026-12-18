from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from httpx import AsyncClient, Timeout

from .agent import AgentRequest, AgentResult, run_agent
from .agent_tools import Decision, DecisionResult, PaperList, PolicyError, ReadingList
from .llm import Settings, analyze_abstract, analyze_abstract_sgr, review_papers
from .retriever import BM25Retriever, load_papers
from .schemas import (
    AnalyzeRequest, ErrorResponse, PaperAnalysis, ReviewRequest, ReviewResponse,
    SearchRequest, SearchResponse, SGRPaperAnalysis,
)


RESEARCH_QUESTION = "Помогает ли интервальное повторение запоминать термины?"
REQUEST_EXAMPLES = {
    "with_method": {
        "summary": "Аннотация с описанием метода",
        "value": {
            "research_question": RESEARCH_QUESTION,
            "abstract": (
                "Цель исследования — оценить влияние интервального повторения на запоминание терминов. "
                "В эксперименте 60 студентов случайным образом разделили на две группы: "
                "интервального и обычного повторения. "
                "Через неделю группа интервального повторения вспомнила больше терминов."
            ),
            "temperature": 0,
        },
    },
    "without_method": {
        "summary": "Аннотация без описания метода",
        "value": {
            "research_question": RESEARCH_QUESTION,
            "abstract": (
                "Цель исследования — оценить влияние интервального повторения на запоминание терминов. "
                "Авторы сообщают об улучшении запоминания терминов при интервальном повторении."
            ),
            "temperature": 0,
        },
    },
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings()
    headers = {}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key.get_secret_value()}"

    async with AsyncClient(
        base_url=f"{str(settings.base_url).rstrip('/')}/",
        headers=headers,
        timeout=Timeout(settings.timeout_seconds, connect=5.0),
    ) as client:
        app.state.settings = settings
        app.state.llm_client = client
        app.state.retriever = BM25Retriever(load_papers())
        app.state.reading_list = ReadingList()
        yield


app = FastAPI(
    title="AI Research Automation",
    description="Анализ аннотаций научных статей для обзора литературы.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


ANALYSIS_ERRORS = {
    400: {"description": "Некорректная кодировка тела запроса"},
    502: {"model": ErrorResponse, "description": "Ошибка модели, формата ответа или цитаты"},
    503: {"model": ErrorResponse, "description": "Сервер модели недоступен"},
    504: {"model": ErrorResponse, "description": "Тайм-аут ответа модели"},
}


@app.post("/papers/analyze", summary="Подготовить карточку статьи", responses=ANALYSIS_ERRORS)
async def analyze_paper(
    payload: Annotated[AnalyzeRequest, Body(openapi_examples=REQUEST_EXAMPLES)],
    request: Request,
) -> PaperAnalysis:
    """Извлекает сведения из аннотации и оценивает её связь с вопросом исследователя."""
    return await analyze_abstract(payload, request.app.state.llm_client, request.app.state.settings)


@app.post("/papers/analyze/sgr", summary="Подготовить карточку с обоснованием", responses=ANALYSIS_ERRORS)
async def analyze_paper_sgr(
    payload: Annotated[AnalyzeRequest, Body(openapi_examples=REQUEST_EXAMPLES)],
    request: Request,
) -> SGRPaperAnalysis:
    """Показывает извлечённые сведения и сопоставление с вопросом перед итоговой меткой."""
    return await analyze_abstract_sgr(payload, request.app.state.llm_client, request.app.state.settings)


SEARCH_EXAMPLE = {"research_question": "Как изменился результат теста после поправки на исходную подготовку?", "top_k": 3}


@app.post("/papers/search", summary="Найти работы по вопросу")
async def search_papers(
    payload: Annotated[SearchRequest, Body(examples=[SEARCH_EXAMPLE])], request: Request,
) -> SearchResponse:
    """Поиск BM25 по учебной коллекции без обращения к модели."""
    hits = request.app.state.retriever.search(payload.research_question, payload.top_k)
    return SearchResponse(sources=hits)


@app.post("/papers/review", summary="Подготовить обзор с цитатами", responses=ANALYSIS_ERRORS)
async def prepare_review(
    payload: Annotated[ReviewRequest, Body(examples=[SEARCH_EXAMPLE | {"temperature": 0}])],
    request: Request,
) -> ReviewResponse:
    """Находит работы и проверяет ссылки на фрагменты, выбранные моделью для каждого вывода."""
    state = request.app.state
    hits = state.retriever.search(payload.research_question, payload.top_k)
    return await review_papers(payload, hits, state.llm_client, state.settings)


@app.post("/agent/run", summary="Поручить агенту отбор статьи", responses=ANALYSIS_ERRORS)
async def agent_run(payload: AgentRequest, request: Request) -> AgentResult:
    """Запускает агента. Запись возможна только через отдельное подтверждение."""
    state = request.app.state
    return await run_agent(payload, state.retriever, state.reading_list, state.llm_client, state.settings)


@app.post("/agent/confirm", summary="Подтвердить или отклонить добавление",
          responses={409: {"description": "Заявка отсутствует или истекла"}})
async def agent_confirm(payload: Decision, request: Request) -> DecisionResult:
    """Однократно применяет решение к работе из предварительного просмотра."""
    try:
        return request.app.state.reading_list.decide(payload)
    except PolicyError as exc:
        raise HTTPException(409, detail=str(exc)) from exc


@app.get("/agent/reading-list", summary="Посмотреть локальный список чтения")
async def agent_reading_list(request: Request) -> PaperList:
    return request.app.state.reading_list.contents()
