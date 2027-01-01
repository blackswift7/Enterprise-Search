import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

from answer_search import answer_question, answer_request, verify_citation
from answer_completeness import comparison_part_supported, time_comparison_parts
from answer_verifier import agreed_span, case_context_matches, matching_approval_scope, verified_candidates
from evidence_search import expanded_evidence, focused_query
from question_planner import plan_question
from time_evidence import find_time_evidence, slot_matches, time_evidence_plan


def insert(db, *hits):
    db.executemany("""INSERT INTO passages (rowid, doc_id, source_type, title, passage, ordinal)
                      VALUES (:rowid, :doc_id, :source_type, :title, :passage, :ordinal)""", hits)


class FakeReader:
    def __init__(self, candidates):
        self.items = candidates

    def candidates(self, question, hits):
        return iter(self.items)


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.hit = dict(rowid=1, doc_id="policy", title="Access Policy", source_type="wiki",
                        ordinal=1, passage="Contractor access expires after 30 days.")
        self.db.execute("""CREATE TABLE passages
            (doc_id TEXT, title TEXT, source_type TEXT, ordinal INTEGER, passage TEXT)""")
        insert(self.db, self.hit)

    def answer(self, candidates, question="How long does contractor access last?"):
        with patch("answer_search.retrieve", return_value=[self.hit]):
            return answer_question(self.db, FakeReader(candidates), question, margin=5.0)

    def test_exact_quote_with_verified_passage(self):
        start = self.hit["passage"].index("30 days")
        result = self.answer([(self.hit, 9.0, start, start + len("30 days"))])
        self.assertEqual(result["answer"], "30 days")
        self.assertTrue(verify_citation(self.db, result))
        for field, value in (("rowid", 2), ("doc_id", "invented-id"), ("ordinal", 2), ("title", "Other")):
            with self.subTest(field=field):
                altered = {**result, "citations": [{**result["citations"][0], field: value}]}
                self.assertFalse(verify_citation(self.db, altered))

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

    def test_content_word_search_leaves_the_reader_question_unchanged(self):
        question = "How long does contractor access last?"
        reader = FakeReader([])
        with (patch("answer_search.retrieve", return_value=[self.hit]) as find,
              patch.object(reader, "candidates", return_value=[]) as read):
            answer_question(self.db, reader, question, 5.0, evidence="content-words")
        self.assertEqual(find.call_args.args[3], "long contractor access last")
        self.assertEqual(read.call_args.args[0], question)

    def test_multiple_parts_have_distinct_verified_citations(self):
        second = dict(rowid=2, doc_id="handbook", title="Regression Handbook", source_type="wiki",
                      ordinal=2, passage="High-variance tasks need 500 requests.")
        insert(self.db, second)
        parts = ["How long does contractor access last?", "How many requests are required?"]
        reader = FakeReader([])

        def find(_, index, model, question, mode):
            return [self.hit] if question == focused_query(parts[0]) else [second]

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
        self.assertEqual(observed, [focused_query(part) for part in plan_question(question)])
        self.assertEqual(result, {"status": "insufficient_evidence", "answer": None, "citations": []})


class EvidenceSearchTests(unittest.TestCase):
    def test_focus_keeps_identifiers_and_content_words(self):
        self.assertEqual(focused_query("What is the SUP-991234 rollback policy?"),
                         "sup 991234 rollback policy")

    def test_neighbors_stay_in_the_same_document_and_exclude_duplicates(self):
        with closing(sqlite3.connect(":memory:")) as db:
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


class AnswerVerificationTests(unittest.TestCase):
    def test_timing_boundary_agreement_keeps_after_in_both_reader_orders(self):
        question = "When do vendor support accounts expire?"
        hit = dict(title="Vendor support accounts", passage="Vendor support accounts expire after 72 hours.")
        start = hit["passage"].index("after")
        end = hit["passage"].index(".")
        longer = (start, end)
        shorter = (start + len("after "), end)
        for proposal, review in ((longer, shorter), (shorter, longer)):
            with self.subTest(proposal=proposal):
                verifier = FakeReader([(hit, 6.0, *review)])
                self.assertEqual(list(verified_candidates(question, [(hit, 6.0, *proposal)], verifier, 5)),
                                 [(hit, 6.0, *longer)])

    def test_timing_agreement_rejects_changes_to_meaning_in_both_orders(self):
        question = "When do vendor support accounts expire?"
        examples = (
            ("72 hours or 73 hours", "72 hours", "73 hours"),
            ("72 hours or 72 days", "72 hours", "72 days"),
            ("not after 72 hours", "after 72 hours", "not after 72 hours"),
            ("up to 72 hours", "72 hours", "up to 72 hours"),
            ("before 72 hours", "72 hours", "before 72 hours"),
            ("after 72 hours if pinned", "after 72 hours", "after 72 hours if pinned"),
        )
        for passage, first, second in examples:
            spans = tuple((passage.index(value), passage.index(value) + len(value))
                          for value in (first, second))
            for proposal, review in (spans, spans[::-1]):
                with self.subTest(passage=passage, proposal=proposal):
                    self.assertIsNone(agreed_span(question, {"passage": passage}, proposal, review))

    def test_joint_approval_is_not_a_single_approver_deadline(self):
        question = "What is the turnaround time for security to approve a high risk role?"
        hit = dict(passage="High-risk access: Owner + Security + Finance approval. SLA 48 hours.")
        start = hit["passage"].index("48 hours")
        self.assertFalse(matching_approval_scope(question, hit, start, start + 8))
        hit["passage"] = "High-risk roles: Security approves access within 3 business days."
        start = hit["passage"].index("3 business days")
        self.assertTrue(matching_approval_scope(question, hit, start, start + 15))
        hit["passage"] = "For high-risk systems, Security must approve within 5 business days."
        start = hit["passage"].index("5 business days")
        self.assertFalse(matching_approval_scope(question, hit, start, start + 15))

    def test_explicit_ticket_must_match_the_cited_case(self):
        question = "What was the retry limit for incident SUP-123?"
        hit = dict(title="Incident SUP-124", passage="The incident retry limit was three.")
        self.assertFalse(case_context_matches(question, hit))
        hit["title"] = "Incident SUP-123"
        self.assertTrue(case_context_matches(question, hit))

    def test_review_requires_agreement_on_the_answer_and_sufficient_score(self):
        hit = dict(title="Backup retries", passage="The backup retry limit is 3, not 30.")
        question = "What is the backup retry limit?"
        start = hit["passage"].index("3")
        proposals = [(hit, 2.0, start, start + 1)]
        correct = FakeReader([(hit, 6.0, start, start + 1)])
        different = FakeReader([(hit, 6.0, start + 7, start + 9)])
        weak = FakeReader([(hit, 4.0, start, start + 1)])
        self.assertEqual(list(verified_candidates(question, proposals, correct, 5)), proposals)
        self.assertEqual(list(verified_candidates(question, proposals, different, 5)), [])
        self.assertEqual(list(verified_candidates(question, proposals, weak, 5)), [])

    def test_part_with_unconfirmed_answer_suppresses_preceding_parts(self):
        first = dict(rowid=1, doc_id="a", source_type="wiki", title="Backup retry limit",
                     passage="Backup retry limit: 3.", ordinal=1)
        second = dict(rowid=2, doc_id="b", source_type="wiki", title="Backup retention limit",
                      passage="Backup retention limit: 90 days.", ordinal=1)
        parts = ["What is the backup retry limit?", "What is the backup retention limit?"]
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE passages (doc_id, source_type, title, passage, ordinal)")
            insert(db, first, second)
            reader = FakeReader([])
            verifier = FakeReader([])

            def propose(question, hits):
                part = hits[0]
                quote = "3" if part is first else "90 days"
                start = part["passage"].index(quote)
                return [(part, 6.0, start, start + len(quote))]

            def review(question, hits):
                return propose(question, hits) if hits[0] is first else []

            with (patch("answer_search.retrieve", side_effect=[[first], [second]]),
                  patch.object(reader, "candidates", side_effect=propose),
                  patch.object(verifier, "candidates", side_effect=review)):
                response = answer_request(db, reader, "Backup limits", 5.0, parts, verifier=verifier)
        self.assertEqual(response, {"status": "insufficient_evidence", "answer": None, "citations": []})


class CompletenessTests(unittest.TestCase):
    def test_changed_default_keeps_previous_value_or_abstains(self):
        question = "What is the default cache TTL?"
        for context, expected in (
            ("Cache entries now default to 30 seconds (was 60 seconds).", "30 seconds (was 60 seconds)"),
            ("Cache entries now default to 30 seconds (was ).", None),
        ):
            hit = dict(rowid=1, doc_id="cache", title="Cache policy", source_type="wiki", passage=context, ordinal=1)
            start = context.index("30 seconds")
            reader = FakeReader([(hit, 7.0, start, start + len("30 seconds"))])
            with closing(sqlite3.connect(":memory:")) as db:
                db.execute("CREATE TABLE passages (doc_id, title, source_type, passage, ordinal)")
                insert(db, hit)
                with patch("answer_search.retrieve", return_value=[hit]):
                    result = answer_request(db, reader, question, 5.0, completeness=True)
                self.assertEqual(result["answer"], expected)
                self.assertTrue(verify_citation(db, result))
                if expected is None:
                    self.assertEqual(result["citations"], [])

    def test_comparison_keeps_both_tier_labels(self):
        question = "What is the default wait time, and how does it differ between hosted and dedicated tiers?"
        self.assertEqual(time_comparison_parts(question), [
            "What is the default wait time for the hosted tier?",
            "What is the default wait time for the dedicated tier?",
        ])

    def test_other_tier_duration_cannot_fill_this_tier(self):
        passage = "Hosted waits 5 ms, and Dedicated waits 10 ms."
        start = passage.index("10 ms")
        result = {"answer": "10 ms", "citations": [{"passage": passage, "start": start, "end": start + 5}]}
        self.assertFalse(comparison_part_supported("What is the wait for the hosted tier?", result))
        self.assertTrue(comparison_part_supported("What is the wait for the dedicated tier?", result))


class TargetedTimeEvidenceTests(unittest.TestCase):
    def test_tier_values_are_bound_to_their_own_labels(self):
        hit = {"passage": "Set the default to 10ms for Dedicated and 5ms for Hosted."}
        self.assertEqual([value for value, _, _ in slot_matches(hit, "Hosted", False)], ["5ms"])
        self.assertEqual([value for value, _, _ in slot_matches(hit, "Dedicated", False)], ["10ms"])

    def test_archive_quote_keeps_the_condition_and_ignores_the_age_cutoff(self):
        text = "Snapshots older than 7 days may be kept in cold archive for 90 days if pinned."
        matches = list(slot_matches({"passage": text}, "cold archive", True))
        self.assertEqual(matches, [("90 days", 0, len(text))])

    def test_in_memory_cache_label_can_be_split_by_the_sentence(self):
        text = "Local ephemeral cache: snapshots are kept in-memory for 30s."
        matches = list(slot_matches({"passage": text}, "in-memory cache", True))
        self.assertEqual(matches, [("30s", 0, len(text))])

    def test_missing_tier_withholds_the_entire_comparison(self):
        question = "What is the default wait time, and how does it differ between hosted and dedicated tiers?"
        plan = time_evidence_plan(question)
        hit = dict(doc_id="policy", title="Default wait time by tier",
                   passage="The wait is 5ms for Hosted.", ordinal=1)
        with patch("time_evidence.expanded_evidence", return_value=[hit]):
            self.assertIsNone(find_time_evidence(None, question, plan))


if __name__ == "__main__":
    unittest.main()
