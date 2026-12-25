import sqlite3
import unittest
from unittest.mock import patch

from answer_search import answer_question, answer_request, verify_citation
from evidence_search import expanded_evidence, focused_query
from question_planner import plan_question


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

    def test_multiple_parts_have_distinct_verified_citations(self):
        second = dict(doc_id="handbook", title="Regression Handbook", source_type="wiki",
                      ordinal=2, passage="High-variance tasks need 500 requests.")
        self.db.execute("INSERT INTO passages VALUES (?, ?, ?, ?, ?)", tuple(second.values()))
        parts = ["How long does contractor access last?", "How many requests are required?"]
        reader = FakeReader([])

        def find(_, index, model, question, mode):
            return [self.hit] if question == parts[0] else [second]

        def choose(question, hits):
            text = "30 days" if question == parts[0] else "500 requests"
            start = hits[0]["passage"].index(text)
            return [(hits[0], 9.0, start, start + len(text))]

        with patch("answer_search.retrieve", side_effect=find), patch.object(reader, "candidates", side_effect=choose):
            result = answer_request(self.db, reader, " ".join(parts), margin=5.0)
            self.assertEqual(result["answer"], "1. 30 days [1]\n2. 500 requests [2]")
            self.assertEqual([item["doc_id"] for item in result["citations"]], ["policy", "handbook"])
            self.db.execute("DELETE FROM passages WHERE doc_id = 'handbook'")
            incomplete = answer_request(self.db, reader, " ".join(parts), margin=5.0)
            self.assertEqual(incomplete, {"status": "insufficient_evidence", "answer": None, "citations": []})

    def test_unplanned_dependent_question_abstains(self):
        reader = FakeReader([(self.hit, 9.0, 32, 39)])
        self.assertEqual(answer_request(self.db, reader, "What is the time and how do I renew it?", 5.0),
                         {"status": "insufficient_evidence", "answer": None, "citations": []})

    def test_planner_repeats_scope_for_every_part(self):
        question = "In the access policy, what is the expiry period, and who approves extensions?"
        self.assertEqual(plan_question(question), [
            "In the access policy, what is the expiry period?",
            "In the access policy, who approves extensions?",
        ])

    def test_planner_resolves_threshold_duration_without_filling_in_a_value(self):
        question = "In the runbook, what latency threshold triggers escalation, and how long does it need to be sustained?"
        self.assertEqual(plan_question(question), [
            "In the runbook, what latency threshold triggers escalation?",
            "In the runbook, How long must the latency threshold be exceeded to trigger escalation?",
        ])

    def test_planner_preserves_a_single_question_with_and_in_its_document_name(self):
        question = "What is the contractor expiry period according to the access and permissions playbook?"
        self.assertEqual(plan_question(question), [question])

    def test_limit_inherits_measure_without_dropping_time_qualifier(self):
        question = "What temperature range is normal in the lobby during the day, and what maximum is allowed at night?"
        self.assertEqual(plan_question(question), [
            "What temperature range is normal in the lobby during the day?",
            "in the lobby, what maximum temperature level is allowed at night?",
        ])

    def test_automatic_plan_abstains_when_one_cited_part_is_missing(self):
        question = "In the access policy, what is the expiry period, and who approves extensions?"
        start = self.hit["passage"].index("30 days")
        observed = []

        def find(_, index, model, part, mode):
            observed.append(part)
            return [self.hit] if "expiry" in part else []

        def choose(part, hits):
            return [(hits[0], 7.0, start, start + len("30 days"))] if hits else []

        reader = FakeReader([])
        with patch("answer_search.retrieve", side_effect=find), patch.object(reader, "candidates", side_effect=choose):
            result = answer_request(self.db, reader, question, 5.0)
        self.assertEqual(observed, plan_question(question))
        self.assertEqual(result, {"status": "insufficient_evidence", "answer": None, "citations": []})


class EvidenceSearchTests(unittest.TestCase):
    def test_focus_keeps_identifiers_and_content_words(self):
        self.assertEqual(focused_query("What is the SUP-991234 rollback policy?"),
                         "sup 991234 rollback policy")

    def test_neighbors_stay_in_the_same_document_and_exclude_duplicates(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE passages (doc_id, source_type, title, passage, ordinal)")
            db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?)", [
                ("previous", "wiki", "Previous", "Unrelated content", 1),
                ("wanted", "wiki", "Policy", "Rollback requirements", 1),
                ("wanted", "wiki", "Policy", "Approval details", 2),
                ("next", "wiki", "Next", "Different document", 1),
            ])
            with patch("evidence_search.lexical", side_effect=[[2], [2]]):
                hits = expanded_evidence(db, "What are the rollback requirements?")
        self.assertEqual([(hit["doc_id"], hit["ordinal"]) for hit in hits],
                         [("wanted", 1), ("wanted", 2)])


if __name__ == "__main__":
    unittest.main()
