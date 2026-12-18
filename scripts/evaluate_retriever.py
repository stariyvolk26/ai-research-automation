"""Оценка поиска без вызовов модели. Запуск из корня: python -m scripts.evaluate_retriever."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from app.retriever import B, CORPUS_PATH, K1, BM25Retriever, load_papers
from app.schemas import Paper, Text


DATA_DIR = CORPUS_PATH.parents[1] / "examples" / "retrieval"
CUTOFFS = (1, 3, 5)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query_id: Text
    scenario: Literal["specific", "topic", "paraphrase", "cross_language", "absent"]
    text: Text = Field(max_length=500)


class Qrel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query_id: Text
    corpus_id: Text
    score: int = Field(ge=1, le=2)


def judgments(
    queries: list[Query], labels: list[Qrel], papers: list[Paper],
) -> dict[str, dict[str, int]]:
    grades: dict[str, dict[str, int]] = {q.query_id: {} for q in queries}
    texts = {" ".join(q.text.casefold().split()) for q in queries}
    if not queries or len(grades) != len(queries) or len(texts) != len(queries):
        raise ValueError("Нужны вопросы с уникальными идентификаторами и текстами.")
    doc_ids = {paper.doc_id for paper in papers}
    for row in labels:
        if row.query_id not in grades or row.corpus_id not in doc_ids:
            raise ValueError(f"Неизвестный вопрос или документ в Qrels: {row}")
        if row.corpus_id in grades[row.query_id]:
            raise ValueError(f"Повтор пары в Qrels: {row}")
        grades[row.query_id][row.corpus_id] = row.score
    for q in queries:
        scores = grades[q.query_id].values()
        if q.scenario == "absent" and scores:
            raise ValueError(f"У вопроса вне коллекции есть оценки: {q.query_id}")
        if q.scenario != "absent" and 2 not in scores:
            raise ValueError(f"Нет прямого ответа в Qrels: {q.query_id}")
    return grades


def dcg(scores: list[int]) -> float:
    return sum(score / math.log2(rank + 1) for rank, score in enumerate(scores, 1))


def metrics(ranking: list[str], grades: dict[str, int], k: int) -> dict[str, float]:
    relevant = list(grades.values()).count(2)
    if not relevant or k < 1:
        raise ValueError("Нужны хотя бы один прямой ответ и положительная глубина.")
    scores = [grades.get(doc_id, 0) for doc_id in ranking[:k]]
    hits = scores.count(2)
    ideal = sorted(grades.values(), reverse=True)[:k]
    return {
        "recall": hits / relevant,
        "hit": float(hits > 0),
        "precision": hits / k,
        "mrr": 1 / (scores.index(2) + 1) if hits else 0.0,
        "ndcg": dcg(scores) / dcg(ideal),
    }


def summarize(rows: list[dict]) -> dict:
    summary = {"queries": len(rows)}
    for k in CUTOFFS:
        values = [row["metrics"][str(k)] for row in rows]
        summary[str(k)] = {
            key: round(mean(result[key] for result in values), 6) for key in values[0]
        }
        summary[str(k)]["mean_returned"] = round(mean(min(k, len(r["ranking"])) for r in rows), 6)
    return summary


def checksum(records: list[BaseModel]) -> str:
    # Одинаковые данные дают одинаковую сумму при разных отступах и переводах строк.
    data = json.dumps([row.model_dump() for row in records], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def evaluate(papers: list[Paper], queries: list[Query], labels: list[Qrel]) -> dict:
    grades = judgments(queries, labels, papers)
    retriever = BM25Retriever(papers)
    results = []
    for query in queries:
        gold = grades[query.query_id]
        hits = retriever.search(query.text, max(CUTOFFS))
        ranking = [
            {"rank": rank, "doc_id": hit.doc_id, "bm25": round(hit.score, 8),
             "grade": gold.get(hit.doc_id, 0)}
            for rank, hit in enumerate(hits, 1)
        ]
        row = {"query_id": query.query_id, "scenario": query.scenario, "ranking": ranking}
        if query.scenario == "absent":
            row["correct_empty"] = not hits
        else:
            ids = [hit.doc_id for hit in hits]
            row["metrics"] = {str(k): metrics(ids, gold, k) for k in CUTOFFS}
        results.append(row)

    positive = [row for row in results if row["scenario"] != "absent"]
    negative = [row for row in results if row["scenario"] == "absent"]
    empty = sum(row["correct_empty"] for row in negative)
    groups = sorted({row["scenario"] for row in positive})
    summary = {
        "answerable": summarize(positive) if positive else None,
        "scenarios": {
            group: summarize([row for row in positive if row["scenario"] == group])
            for group in groups
        },
        "absent": {
            "queries": len(negative), "correct_empty": empty,
            "empty_rate": round(empty / len(negative), 6) if negative else None,
        },
    }
    for row in positive:
        for values in row["metrics"].values():
            for name in values:
                values[name] = round(values[name], 6)
    return {
        "retriever": {"algorithm": "BM25", "k1": K1, "b": B, "cutoffs": list(CUTOFFS)},
        "inputs": {
            "papers": len(papers), "queries": len(queries), "qrels": len(labels),
            "sha256": {
                "papers": checksum(papers), "queries": checksum(queries), "qrels": checksum(labels),
            },
        },
        "summary": summary,
        "results": results,
    }


def benchmark(papers: list[Paper], queries: list[Query], repeats: int) -> None:
    retriever = BM25Retriever(papers)
    for query in queries:
        retriever.search(query.text)
    samples = []
    for _ in range(repeats):
        for query in queries:
            start = perf_counter_ns()
            retriever.search(query.text)
            samples.append((perf_counter_ns() - start) / 1000)
    p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
    print(f"Поиск при k=3, {len(samples)} замеров: медиана {median(samples):.2f} мкс, p95 {p95:.2f} мкс")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнить выдачу BM25 с разметкой Qrels.")
    parser.add_argument("--corpus", type=Path, default=CORPUS_PATH)
    parser.add_argument("--queries", type=Path, default=DATA_DIR / "queries.json")
    parser.add_argument("--qrels", type=Path, default=DATA_DIR / "qrels.json")
    parser.add_argument("--output", type=Path, default=Path("results/retrieval.json"))
    parser.add_argument("--benchmark", type=int, default=0, help="Сколько раз повторить набор для замера времени")
    args = parser.parse_args()
    if args.benchmark < 0:
        parser.error("Число повторов не может быть отрицательным.")
    if any(args.output.resolve() == path.resolve() for path in (args.corpus, args.queries, args.qrels)):
        parser.error("Файл результата должен отличаться от входных файлов.")
    try:
        papers = load_papers(args.corpus)
        queries = TypeAdapter(list[Query]).validate_json(args.queries.read_bytes())
        labels = TypeAdapter(list[Qrel]).validate_json(args.qrels.read_bytes())
        report = evaluate(papers, queries, labels)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["summary"], indent=2))
    if args.benchmark:
        benchmark(papers, queries, args.benchmark)


if __name__ == "__main__":
    main()
