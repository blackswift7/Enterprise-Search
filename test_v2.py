"""Test the version 2 corpus choice and index code without downloads or a Qdrant server."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from v2_corpus import choose, development_questions, order, passage_count

try:
    from qdrant_client import QdrantClient
    import v2_compare
    import v2_index
except ImportError:
    QdrantClient = None


class CorpusTests(unittest.TestCase):
    def test_other_splits_are_never_parsed(self):
        with tempfile.TemporaryDirectory() as folder:
            questions, manifest = Path(folder, "q.jsonl"), Path(folder, "m.json")
            # The test row is broken JSON, so parsing it would raise an error.
            questions.write_text('{"question_id": "qst_0001", "question": "a"}\n'
                                 '{"question_id": "qst_0002", BROKEN\n', encoding="utf-8")
            manifest.write_text(json.dumps({
                "questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
                "splits": {"development": ["qst_0001"], "test": ["qst_0002"]}}), encoding="utf-8")
            rows = development_questions(questions, manifest)
        self.assertEqual([row["question_id"] for row in rows], ["qst_0001"])

    def test_passage_count_matches_the_chunking_rule(self):
        for words, expected in ((0, 0), (1, 1), (160, 1), (161, 2), (290, 2), (291, 3)):
            self.assertEqual(passage_count("w " * words), expected, words)

    def test_choice_is_repeatable_and_keeps_every_reference(self):
        questions = [{"question_id": f"q{n}", "expected_doc_ids": [f"d{n}"]} for n in range(5)]
        questions.append({"question_id": "none", "expected_doc_ids": []})
        ids = [f"d{n}" for n in range(100)]
        chosen, references, documents = choose(questions, ids, lambda _: 2, target=40, reference_limit=20)
        self.assertEqual(choose(questions[::-1], ids[::-1], lambda _: 2, 40, 20)[2], documents)
        self.assertEqual((len(chosen), len(documents)), (5, 20))
        self.assertLessEqual(references, set(documents))
        self.assertEqual(documents, sorted(documents, key=order))

    def test_questions_are_dropped_when_references_do_not_fit(self):
        questions = [{"question_id": f"q{n}", "expected_doc_ids": [f"d{n}"]} for n in range(5)]
        chosen, references, _ = choose(questions, [f"d{n}" for n in range(9)], lambda _: 2, 10, 6)
        self.assertEqual((len(chosen), len(references)), (3, 3))


class FakeModel:
    """Return a repeatable vector for each text and count the calls."""
    def __init__(self):
        self.seen = []

    def passage_embed(self, texts, batch_size):
        for text in texts:
            self.seen.append(text)
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
            yield np.random.default_rng(seed).normal(size=v2_index.DIMENSIONS)

    query_embed = passage_embed


@unittest.skipUnless(QdrantClient, "qdrant-client is not installed")
class IndexTests(unittest.TestCase):
    rows = [(n, f"doc{n}", "slack", f"title {n}", "word " * (n % 7), 1) for n in range(1, 301)]

    def embed(self, model, folder, origin="a"):
        with contextlib.redirect_stdout(io.StringIO()):
            return v2_index.embed_all(model, self.rows, Path(folder), origin)

    def test_interrupted_embedding_resumes_and_rejects_another_corpus(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.embed(FakeModel(), folder), 300)
            full = v2_index.load_vectors(self.rows, Path(folder), "a")
            Path(folder, "000128.npy").unlink()
            self.assertEqual(self.embed(FakeModel(), folder), 128)
            np.testing.assert_array_equal(v2_index.load_vectors(self.rows, Path(folder), "a"), full)
            with self.assertRaises(ValueError):
                self.embed(FakeModel(), folder, origin="b")

    def test_qdrant_returns_the_same_results_as_faiss(self):
        model = FakeModel()
        vectors = v2_index.encode(model, [v2_index.embed_text(row) for row in self.rows])
        with contextlib.closing(QdrantClient(":memory:")) as client:
            v2_index.load_qdrant(client, self.rows, vectors)
            result = v2_index.check(client, model, self.rows, vectors)
        self.assertEqual(result["exact_same_allowing_ties"], result["queries"])

    def test_only_tied_scores_may_differ(self):
        same = v2_index.same_results
        self.assertTrue(same([(1, .9), (2, .5)], [(1, .9), (3, .5)]))
        self.assertTrue(same([(1, .9), (2, .9)], [(2, .9), (1, .9)]))
        self.assertFalse(same([(1, .9), (2, .5)], [(3, .9), (2, .5)]))
        self.assertFalse(same([(1, .9), (2, .5)], [(1, .9), (2, .4)]))



@unittest.skipUnless(QdrantClient, "qdrant-client is not installed")
class ComparisonTests(unittest.TestCase):
    def test_sign_test_needs_six_changes_in_one_direction(self):
        self.assertEqual(v2_compare.sign_test(0, 0), 1)
        self.assertEqual(v2_compare.sign_test(5, 0), 0.0625)
        self.assertEqual(v2_compare.sign_test(6, 0), 0.03125)
        self.assertEqual(v2_compare.sign_test(2, 7), v2_compare.sign_test(7, 2))

    def test_every_condition_is_required(self):
        good = dict(better=8, worse=0, sign_test_p=0.01, recall_change=0.02, MAP_change=0.0)
        self.assertTrue(v2_compare.verdict(good, 5000)["beats"])
        for change in (dict(recall_change=0.019), dict(sign_test_p=0.05), dict(MAP_change=-0.001),
                       dict(better=0, worse=8)):
            self.assertFalse(v2_compare.verdict({**good, **change}, 5000)["beats"], change)
        slow = v2_compare.verdict(good, 5001)
        self.assertEqual((slow["beats"], slow["only_too_slow"]), (False, True))

    def test_qdrant_gets_credit_only_when_both_are_beaten(self):
        def state(beats):
            return dict(beats=beats, only_too_slow=False, significantly_worse=False)
        credited = [v2_compare.conclude(state(a), state(e))["qdrant"].startswith("Qdrant adds")
                    for a in (True, False) for e in (True, False)]
        self.assertEqual(credited, [True, False, False, False])

    def test_reranked_methods_differ_only_in_their_first_search(self):
        class Recorder(v2_compare.Searcher):
            def __init__(self):
                self.calls = []

            def bm25(self, question, limit):
                self.calls.append(("bm25", limit))
                return list(range(1, limit + 1))

            def semantic(self, question, limit):
                self.calls.append(("semantic", limit))
                return list(range(101, 101 + limit))

            def rerank(self, question, ids):
                self.calls.append(("rerank", len(ids)))
                return ids[::-1]

        expected = {"A": [("bm25", 10)], "B": [("semantic", 10)], "C": [("bm25", 40), ("semantic", 40)],
                    "D": [("bm25", 40), ("semantic", 40), ("rerank", 20)],
                    "E": [("bm25", 20), ("rerank", 20)]}
        for method, calls in expected.items():
            searcher = Recorder()
            self.assertEqual(len(searcher.search(method, "q")), 10)
            self.assertEqual(searcher.calls, calls)


if __name__ == "__main__":
    unittest.main()
