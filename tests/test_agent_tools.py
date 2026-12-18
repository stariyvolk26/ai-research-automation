import unittest
from unittest.mock import patch

from pydantic import ValidationError

from app.agent_tools import (
    CompareArgs, Decision, PolicyError, ReadArgs, ReadingList, SaveArgs, SearchArgs, Session,
    compare_counts, read_paper, save_paper, search_papers, tool_schemas,
)
from app.retriever import BM25Retriever, load_papers


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(BM25Retriever(load_papers()), "Изучи A5")

    def test_search_then_read(self):
        result = search_papers(self.session, SearchArgs(query="испанских слов"))
        self.assertEqual(result.papers[0].doc_id, "D2")
        self.assertLessEqual(len(result.papers), 3)
        self.assertNotIn("abstract", result.papers[0].model_dump())
        self.assertIn("шесть слов", read_paper(self.session, ReadArgs(doc_id="D2")).abstract)
        self.assertEqual(search_papers(self.session, SearchArgs(query="квазары")).papers, [])

    def test_unavailable_and_unobserved_papers(self):
        self.session.task = "Уточни Z99 и A50"
        for key in ("Z99", "A5", "B1"):
            with self.assertRaises(PolicyError):
                read_paper(self.session, ReadArgs(doc_id=key))

    def test_numbers_must_be_grounded(self):
        args = CompareArgs(first=18, second=14)
        with self.assertRaises(PolicyError):
            compare_counts(self.session, args)
        read_paper(self.session, ReadArgs(doc_id="A5"))
        self.assertEqual(compare_counts(self.session, args).difference, 4)
        self.assertEqual(compare_counts(self.session, CompareArgs(first=14, second=18)).difference, -4)
        self.assertEqual(compare_counts(self.session, CompareArgs(first=12, second=12)).difference, 0)
        with self.assertRaises(PolicyError):
            compare_counts(self.session, CompareArgs(first=18, second=12))
        self.session.task = "A5, -2, 9.5"
        with self.assertRaises(PolicyError):
            compare_counts(self.session, CompareArgs(first=2, second=5))

    def test_strict_schemas(self):
        for value in ("2", -2, 2.5, True, 1_000_001):
            with self.assertRaises(ValidationError):
                CompareArgs(first=value, second=2)
        with self.assertRaises(ValidationError):
            SaveArgs(doc_id="A5", approve=True)
        self.assertEqual(len(tool_schemas(False)), 3)
        self.assertEqual(len(tool_schemas(True)), 4)

    def test_save_policy_and_expiry(self):
        args = SaveArgs(doc_id="A5")
        with self.assertRaises(PolicyError):
            save_paper(self.session, args)
        self.session.allow_save = True
        with self.assertRaises(PolicyError):
            save_paper(self.session, args)
        read_paper(self.session, ReadArgs(doc_id="A5"))
        proposal = save_paper(self.session, args)
        collection = ReadingList()
        with patch("app.agent_tools.monotonic", side_effect=[10, 610]):
            token = collection.propose(proposal)
            with self.assertRaises(PolicyError):
                collection.decide(Decision(token=token, approve=True))
        self.assertEqual(collection.contents().papers, [])

    def test_idempotent_list(self):
        self.session.allow_save = True
        read_paper(self.session, ReadArgs(doc_id="A5"))
        proposal = save_paper(self.session, SaveArgs(doc_id="A5"))
        collection = ReadingList()
        for status in ("saved", "already_saved"):
            token = collection.propose(proposal)
            self.assertEqual(collection.decide(Decision(token=token, approve=True)).status, status)
        self.assertEqual(len(collection.contents().papers), 1)
