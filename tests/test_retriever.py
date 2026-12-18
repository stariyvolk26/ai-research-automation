import math
import unittest

from app.retriever import BM25Retriever, tokenize
from app.schemas import Paper


def paper(doc_id: str, abstract: str) -> Paper:
    return Paper(doc_id=doc_id, title="Тест", abstract=abstract)


class RetrieverTests(unittest.TestCase):
    def test_normalization_and_missing_words(self) -> None:
        self.assertEqual(tokenize("Как изменился СЧЁТ на 12,5?"), ["изменился", "счет", "12.5"])
        retriever = BM25Retriever([paper("1", "Счёт 12,5")])
        self.assertEqual(retriever.search("и в на"), [])
        self.assertEqual(retriever.search("квазары"), [])
        self.assertEqual(retriever.search("счет 12.5"), retriever.search("12,5 счёт счёт"))

    def test_term_frequency_saturates_and_length_is_normalized(self) -> None:
        retriever = BM25Retriever([paper("a", "слово слово"), paper("b", "слово текст текст текст")])
        a, b = retriever.search("слово")
        self.assertEqual([a.doc_id, b.doc_id], ["a", "b"])
        idf = math.log(1 + 0.5 / 2.5)
        self.assertAlmostEqual(a.score, idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 4)))
        self.assertAlmostEqual(b.score, idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 5 / 4)))

    def test_ties_and_limit(self) -> None:
        retriever = BM25Retriever([paper("b", "текст"), paper("a", "текст"), paper("c", "другое")])
        self.assertEqual([p.doc_id for p in retriever.search("текст")], ["a", "b"])
        self.assertEqual([p.doc_id for p in retriever.search("тест", 1)], ["a"])

    def test_rejects_empty_corpus_and_duplicate_ids(self) -> None:
        for records in ([], [paper("a", "текст"), paper("a", "другой")]):
            with self.assertRaises(ValueError):
                BM25Retriever(records)
