from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints


def require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Строка должна содержать текст.")
    return value


Text = Annotated[str, StringConstraints(min_length=1), AfterValidator(require_nonblank)]
Relevance = Literal["high", "medium", "low"]


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    research_question: Text = Field(max_length=500, description="Исследовательский вопрос.")
    abstract: Text = Field(max_length=5000, description="Текст аннотации одной статьи.")
    temperature: float = Field(
        default=0.0,
        ge=0,
        le=2,
        allow_inf_nan=False,
        description="Температура генерации. Передаётся модели без изменений.",
    )


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    summary: Text = Field(description="Краткое изложение одного результата.")
    quote: Text = Field(description="Дословный фрагмент аннотации, подтверждающий результат.")


class PaperAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    objective: Text | None = Field(description="Цель исследования или null, если она не указана.")
    method: Text | None = Field(description="Метод исследования или null, если он не описан.")
    findings: list[Finding] = Field(max_length=3, description="До трёх результатов с цитатами.")
    relevance: Relevance = Field(
        description="Прямая, частичная или слабая связь аннотации с вопросом.",
    )


SourceId = Annotated[int, Field(ge=1)]


class SelectedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    goal: SourceId | None = Field(description="Номер фрагмента с явно сформулированной целью либо null.")
    method: SourceId | None = Field(description="Номер фрагмента с описанием метода либо null.")
    results: list[SourceId] = Field(max_length=3, description="Номера фрагментов с полученными результатами.")


class SelectedQuestionMatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    explanation: Text = Field(max_length=400, description="Краткое сопоставление аннотации с вопросом.")
    source_id: SourceId = Field(description="Номер фрагмента, поясняющего совпадение или различие.")


class SGRSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence: SelectedEvidence = Field(description="Сначала извлеки сведения из аннотации.")
    question_match: SelectedQuestionMatch = Field(description="Затем сопоставь сведения с исследовательским вопросом.")
    relevance: Relevance = Field(description="В конце выбери метку по результату сопоставления.")


class PaperEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    objective: Text | None = Field(description="Фрагмент с явно сформулированной целью либо null.")
    method: Text | None = Field(description="Фрагмент с описанием проведённого или запланированного метода либо null.")
    findings: list[Text] = Field(max_length=3, description="До трёх дословных фрагментов с результатами.")


class RelevanceComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    explanation: Text = Field(max_length=400, description="Краткое сопоставление аннотации с вопросом.")
    quote: Text = Field(description="Дословный фрагмент аннотации для сверки сопоставления.")


class SGRPaperAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    evidence: PaperEvidence = Field(description="Сначала извлеки проверяемые сведения из аннотации.")
    question_match: RelevanceComparison = Field(description="Затем сопоставь сведения с исследовательским вопросом.")
    relevance: Relevance = Field(description="В конце выбери метку по результату сопоставления.")


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    detail: ErrorDetail


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    research_question: Text = Field(max_length=500, description="Вопрос для поиска по коллекции.")
    top_k: int = Field(default=3, ge=1, le=5, description="Максимальное число источников.")


class ReviewRequest(SearchRequest):
    temperature: float = Field(default=0.0, ge=0, le=2, allow_inf_nan=False)


class Paper(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    doc_id: Text = Field(max_length=64)
    title: Text = Field(max_length=300)
    abstract: Text = Field(max_length=5000)


class SearchHit(Paper):
    score: float = Field(gt=0, allow_inf_nan=False, description="Баллы BM25 для данного запроса.")


class SearchResponse(BaseModel):
    sources: list[SearchHit] = Field(description="Найденные работы в порядке убывания баллов.")


class ReviewEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    doc_id: Text = Field(max_length=64)
    fragment_id: SourceId
    summary: Text = Field(max_length=400)


class ReviewSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    findings: list[ReviewEvidence] = Field(max_length=5)


class ReviewFinding(ReviewEvidence):
    quote: Text = Field(description="Дословный фрагмент выбранного источника.")


class ReviewResponse(SearchResponse):
    findings: list[ReviewFinding] = Field(max_length=5)
