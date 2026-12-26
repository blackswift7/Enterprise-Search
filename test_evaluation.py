import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from evidence_removal import NoReader, remove_text, run_case
from retrieval_baseline import cap_per_document, diagnose, fact_located, required_facts, terms
from split_benchmark import DOCUMENTED_IDS, possible_selection, stable_order
from window_search import OVERLAP_WORDS, WINDOW_WORDS, boost_by_document, build, companion_path, ranked_documents, windows


class SplitTests(unittest.TestCase):
    def test_frozen_splits_are_disjoint_and_cover_the_benchmark(self):
        splits = json.loads(Path("benchmark_split.json").read_text(encoding="utf-8"))["splits"]
        ids = [question for members in splits.values() for question in members]
        self.assertEqual(len(ids), 500)
        self.assertEqual(len(set(ids)), 500)
        self.assertLessEqual(DOCUMENTED_IDS, set(splits["regression"]))

    def test_uncertain_exclusions_widen_the_possible_selection(self):
        rows = sorted(({"question_id": f"q{number}"} for number in range(6)), key=stable_order)
        ids = [row["question_id"] for row in rows]
        self.assertEqual(possible_selection(rows, 2, set()), set(ids[:2]))
        self.assertEqual(possible_selection(rows, 2, {ids[0]}), set(ids[:3]))


class RetrievalDiagnosisTests(unittest.TestCase):
    def test_fact_needs_its_number_and_words_in_one_passage(self):
        fact = "The default upload limit is 10 MiB."
        self.assertTrue(fact_located(fact, [terms("Default upload limit: 10 MiB per file")]))
        self.assertFalse(fact_located(fact, [terms("Default upload limit: 50 MiB per file")]))
        self.assertFalse(fact_located(fact, [terms("Default upload limit"), terms("10 MiB")]))

    def test_prohibitions_are_not_required_facts(self):
        facts = ["The limit is 3.", "The answer must not claim a limit of 5.", "The answer may mention retries."]
        self.assertEqual(required_facts({"answer_facts": facts}), facts[:1])

    def test_document_cap_keeps_rank_order(self):
        hits = [{"doc_id": name, "n": n} for n, name in enumerate("aaab")]
        self.assertEqual([hit["n"] for hit in cap_per_document(hits, 2)], [0, 1, 3])

    def test_diagnosis_separates_document_and_passage_misses(self):
        row = {"answer_facts": ["The limit is 3 retries."]}
        good = {"doc_id": "a", "passage": "The limit is 3 retries."}
        wrong = {"doc_id": "a", "passage": "Unrelated introduction"}
        gold = [terms(good["passage"])]
        self.assertEqual(diagnose(row, {"a"}, [], [], gold), "document_beyond_depth")
        self.assertEqual(diagnose(row, {"a"}, [], [good], gold), "document_below_cutoff")
        self.assertEqual(diagnose(row, {"a"}, [wrong], [wrong, good], gold), "passage_missed")
        self.assertEqual(diagnose(row, {"a"}, [good], [good], gold), "evidence_retrieved")
        self.assertEqual(diagnose(row, {"a"}, [wrong], [wrong], [terms(wrong["passage"])]), "support_unknown")


class WindowSearchTests(unittest.TestCase):
    def test_document_rank_moves_its_passages_up(self):
        hits = [{"doc_id": name, "n": n} for n, name in enumerate("abcb")]
        self.assertEqual([hit["n"] for hit in boost_by_document(hits, ["b"])], [1, 3, 0, 2])
        self.assertEqual(boost_by_document(hits, []), hits)

    def test_windows_overlap_and_cover_every_word(self):
        words = [str(number) for number in range(WINDOW_WORDS + 5)]
        first, second = (window.split() for window in windows(" ".join(words)))
        self.assertEqual(first, words[:WINDOW_WORDS])
        self.assertEqual(second, words[WINDOW_WORDS - OVERLAP_WORDS:])
        self.assertEqual(list(windows("short text")), ["short text"])

    def test_one_window_with_every_word_beats_a_partial_match(self):
        with tempfile.TemporaryDirectory() as folder:
            database, corpus = Path(folder) / "index.sqlite", Path(folder) / "documents.jsonl"
            texts = {"spread": "alpha intro. " + "filler " * 5 + "beta detail. gamma note.",
                     "partial": "alpha alpha only", "other": "unrelated text"}
            rows = [{"doc_id": name, "title": "", "content": text} for name, text in texts.items()]
            corpus.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with closing(sqlite3.connect(database)) as db:
                db.execute("CREATE TABLE indexed_documents (id TEXT PRIMARY KEY)")
                db.executemany("INSERT INTO indexed_documents VALUES (?)", [(name,) for name in texts])
                db.commit()
            self.assertEqual(build(database, corpus)["documents"], 3)
            with closing(sqlite3.connect(companion_path(database))) as companion:
                self.assertEqual(ranked_documents(companion, "alpha beta gamma"), ["spread", "partial"])
                self.assertEqual(ranked_documents(companion, ""), [])
            corpus.write_text(json.dumps(rows[0]), encoding="utf-8")
            with self.assertRaises(ValueError):
                build(database, corpus)


class EvidenceRemovalTests(unittest.TestCase):
    QUESTION = "What is the default wait time, and how does it differ between hosted and dedicated tiers?"

    def setUp(self):
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.execute("""CREATE VIRTUAL TABLE passages USING fts5(doc_id UNINDEXED,
            source_type UNINDEXED, title, passage, ordinal UNINDEXED)""")
        self.text = "Default wait time is 10ms for Dedicated and 5ms for Hosted."
        self.db.execute("INSERT INTO passages VALUES ('wait', 'github', 'Wait time by tier', ?, 1)", (self.text,))

    def test_missing_value_withholds_everything_and_rolls_back(self):
        case = dict(case_id="hosted", question=self.QUESTION, expected_values=["5ms", "10ms"],
                    remove=[{"doc_id": "wait", "text": "5ms for Hosted"}])
        result = run_case(self.db, case, NoReader())
        self.assertTrue(result["intact_complete"])
        self.assertTrue(result["abstained_after_removal"])
        self.assertEqual(self.db.execute("SELECT passage FROM passages").fetchone()[0], self.text)

    def test_removal_must_match_the_document(self):
        with self.assertRaises(ValueError):
            remove_text(self.db, [{"doc_id": "wait", "text": "7ms"}])


if __name__ == "__main__":
    unittest.main()
