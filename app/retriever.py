"""Лексический поиск по названиям и аннотациям учебной коллекции."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import TypeAdapter

from .schemas import Paper, SearchHit


CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "papers.json"
K1 = 1.2
B = 0.75
WORD = re.compile(r"\d+[.,]\d+|[^\W_]+")
STOP_WORDS = frozenset(
    "а без в во где для до за и из или к как какая какие какой каким когда ли на не о об от "
    "по под при с со у через чем что это the a an and are at by did do for from how in is "
    "of on or to was were what which with".split()
)


def tokenize(text: str) -> list[str]:
    words = WORD.findall(text.casefold().replace("ё", "е"))
    return [word.replace(",", ".") for word in words if word not in STOP_WORDS]


def load_papers(path: Path = CORPUS_PATH) -> list[Paper]:
    return TypeAdapter(list[Paper]).validate_json(path.read_bytes())


class BM25Retriever:
    def __init__(self, papers: list[Paper]) -> None:
        self.papers = {paper.doc_id: paper for paper in papers}
        if not papers or len(self.papers) != len(papers):
            raise ValueError("Нужен непустой корпус с уникальными doc_id.")

        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        lengths = {}
        for paper in papers:
            terms = Counter(tokenize(f"{paper.title} {paper.abstract}"))
            if not terms:
                raise ValueError(f"В документе {paper.doc_id} нет слов для индекса.")
            lengths[paper.doc_id] = terms.total()
            for word, frequency in terms.items():
                self.postings[word][paper.doc_id] = frequency

        size = len(papers)
        average = sum(lengths.values()) / size
        self.norm = {
            doc_id: K1 * (1 - B + B * length / average)
            for doc_id, length in lengths.items()
        }
        self.idf = {
            word: math.log1p((size - len(hits) + 0.5) / (len(hits) + 0.5))
            for word, hits in self.postings.items()
        }

    def search(self, question: str, top_k: int = 3) -> list[SearchHit]:
        if not 1 <= top_k <= 5:
            raise ValueError("Глубина поиска должна быть от 1 до 5.")
        scores: dict[str, float] = defaultdict(float)
        for word in sorted(set(tokenize(question))):
            for doc_id, count in self.postings.get(word, {}).items():
                scores[doc_id] += self.idf[word] * count * (K1 + 1) / (count + self.norm[doc_id])

        ranked = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
        return [
            SearchHit(**self.papers[doc_id].model_dump(), score=scores[doc_id])
            for doc_id in ranked[:top_k]
        ]
