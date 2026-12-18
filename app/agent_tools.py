"""Инструменты локального помощника и граница между предложением и записью."""

import re
import secrets
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .prompts import abstract_fragments
from .retriever import BM25Retriever
from .schemas import Paper, Text


class ToolModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SearchArgs(ToolModel):
    query: Text = Field(max_length=500, description="Ключевые слова из вопроса о публикации.")


class ReadArgs(ToolModel):
    doc_id: Text = Field(max_length=64, description="Код из запроса пользователя или поиска.")


class SaveArgs(ToolModel):
    doc_id: Text = Field(max_length=64, description="Код уже прочитанной работы.")


Count = Annotated[int, Field(ge=0, le=1_000_000)]


class CompareArgs(ToolModel):
    first: Count
    second: Count


class Reference(ToolModel):
    doc_id: str
    title: str


class PaperList(ToolModel):
    papers: list[Reference]


class Difference(ToolModel):
    difference: int


class Proposal(Reference):
    status: Literal["needs_confirmation"] = "needs_confirmation"


class Decision(ToolModel):
    token: str = Field(min_length=32, max_length=128)
    approve: bool


class DecisionResult(Reference):
    status: Literal["saved", "declined", "already_saved"]


class PolicyError(ValueError):
    """Действие заблокировано до изменения состояния."""


class ReadingList:
    """Общий список одного локального пользователя на время жизни процесса."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: dict[str, tuple[float, Reference]] = {}
        self._saved: dict[str, Reference] = {}

    def propose(self, proposal: Proposal) -> str:
        with self._lock:
            now = monotonic()
            self._pending = {k: v for k, v in self._pending.items() if v[0] > now}
            if len(self._pending) >= 100:
                raise PolicyError("Слишком много неподтверждённых заявок.")
            token = secrets.token_urlsafe(32)
            item = Reference(doc_id=proposal.doc_id, title=proposal.title)
            self._pending[token] = (now + 600, item)
            return token

    def decide(self, decision: Decision) -> DecisionResult:
        with self._lock:
            offer = self._pending.pop(decision.token, None)
            if offer is None or offer[0] <= monotonic():
                raise PolicyError("Заявка отсутствует, уже использована или просрочена.")
            item = offer[1]
            status = "declined"
            if decision.approve:
                status = "already_saved" if item.doc_id in self._saved else "saved"
                self._saved[item.doc_id] = item
            return DecisionResult(**item.model_dump(), status=status)

    def contents(self) -> PaperList:
        with self._lock:
            return PaperList(papers=list(self._saved.values()))


@dataclass
class Session:
    retriever: BM25Retriever
    task: str
    allow_save: bool = False
    found: set[str] = field(default_factory=set)
    opened: set[str] = field(default_factory=set)


def search_papers(session: Session, args: SearchArgs) -> PaperList:
    hits = session.retriever.search(args.query, top_k=3)
    session.found.update(p.doc_id for p in hits)
    return PaperList(papers=[Reference(doc_id=p.doc_id, title=p.title) for p in hits])


def read_paper(session: Session, args: ReadArgs) -> Paper:
    key = args.doc_id
    mentioned = re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", session.task, re.IGNORECASE)
    if not mentioned and key not in session.found:
        raise PolicyError("Кода нет в вопросе или выдаче.")
    if key not in session.retriever.papers:
        raise PolicyError("Работы с таким кодом в коллекции нет.")
    session.opened.add(key)
    return session.retriever.papers[key]


def compare_counts(session: Session, args: CompareArgs) -> Difference:
    # Числа из разных фрагментов могут относиться к разным срокам измерения.
    sources = [session.task]
    for key in session.opened:
        sources.extend(abstract_fragments(session.retriever.papers[key].abstract))
    for text in sources:
        numbers = {int(v) for v in re.findall(r"(?<![\w−-])(?<!\d[.,])\d{1,7}(?!\w|[.,]\d)", text)}
        if {args.first, args.second} <= numbers:
            return Difference(difference=args.first - args.second)
    raise PolicyError("Оба числа должны быть в вопросе или в одном фрагменте аннотации.")


def save_paper(session: Session, args: SaveArgs) -> Proposal:
    if not session.allow_save or args.doc_id not in session.opened:
        raise PolicyError("Для заявки нужны разрешение и прочитанная работа.")
    paper = session.retriever.papers[args.doc_id]
    return Proposal(doc_id=paper.doc_id, title=paper.title)


TOOLS = {
    "search_papers": (SearchArgs, search_papers, "Найди заголовки по теме, если код работы неизвестен."),
    "read_paper": (ReadArgs, read_paper, "Открой аннотацию по коду для проверки фактов или перед сохранением."),
    "compare_counts": (CompareArgs, compare_counts, "Вычисли разность first минус second для двух целых чисел."),
    "save_paper": (SaveArgs, save_paper, "Запроси подтверждение добавления прочитанной работы в список чтения."),
}


def tool_schemas(allow_save: bool) -> list[dict]:
    return [
        {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": schema.model_json_schema(), "strict": True,
        }}
        for name, (schema, _, description) in TOOLS.items()
        if allow_save or name != "save_paper"
    ]
