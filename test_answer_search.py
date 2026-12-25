import sqlite3
import unittest
from unittest.mock import patch

from answer_search import answer_question, verify_citation


class FakeReader:
    def __init__(self, candidates):
        self.items = candidates

    def candidates(self, question, hits):
        return iter(self.items)


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.hit = dict(doc_id="policy", title="Access Policy", source_type="wiki",
                        ordinal=1, passage="Contractor access expires after 30 days.")
        self.db.execute("""CREATE TABLE passages
            (doc_id TEXT, title TEXT, source_type TEXT, ordinal INTEGER, passage TEXT)""")
        self.db.execute("INSERT INTO passages VALUES (?, ?, ?, ?, ?)", tuple(self.hit.values()))

    def answer(self, candidates, question="How long does contractor access last?"):
        with patch("answer_search.retrieve", return_value=[self.hit]):
            return answer_question(self.db, FakeReader(candidates), question, margin=5.0)

    def test_exact_quote_with_verified_passage(self):
        start = self.hit["passage"].index("30 days")
        result = self.answer([(self.hit, 9.0, start, start + len("30 days"))])
        self.assertEqual(result["answer"], "30 days")
        self.assertTrue(verify_citation(self.db, result))
        result["citations"][0]["doc_id"] = "invented-id"
        self.assertFalse(verify_citation(self.db, result))

    def test_altered_quote_does_not_verify(self):
        start = self.hit["passage"].index("30 days")
        result = self.answer([(self.hit, 9.0, start, start + len("30 days"))])
        result["answer"] = "90 days"
        result["citations"][0]["quote"] = "90 days"
        self.assertFalse(verify_citation(self.db, result))

    def test_low_score_invalid_span_and_empty_evidence_abstain(self):
        for candidates in ([], [(self.hit, 4.9, 0, 10)], [(self.hit, 8.0, 0, 900)]):
            with self.subTest(candidates=candidates):
                result = self.answer(candidates)
                self.assertEqual(result["status"], "insufficient_evidence")
                self.assertIsNone(result["answer"])
                self.assertEqual(result["citations"], [])
                self.assertTrue(verify_citation(self.db, result))

    def test_blank_question_abstains(self):
        result = self.answer([(self.hit, 9.0, 0, 10)], question="  ")
        self.assertEqual(result["status"], "insufficient_evidence")


if __name__ == "__main__":
    unittest.main()
