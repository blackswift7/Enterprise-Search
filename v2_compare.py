"""Run the version 2 comparison once, following docs/version-2-rule.md.

`run` saves every ranking without looking at a label. `score` then scores the saved rankings.
"""
import argparse
import json
import math
import time
from contextlib import closing
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from evidence_search import focused_query
from v2_corpus import OUTPUT
from v2_index import COLLECTION, DATABASE, URL, encode
from vector_search import (CANDIDATES, MODEL, RERANKER, TOP_K, fuse, latency, lexical, open_db,
                           quality, summarize)

RULE = "docs/version-2-rule.md at commit 9218777"
RANKINGS = OUTPUT / "rankings.json"
RESULTS = Path("results/v2-comparison.json")
METHODS = {"A": "BM25", "B": "Semantic", "C": "Hybrid", "D": "Hybrid + reranking", "E": "BM25 + reranking"}
HNSW_EF = 800
LEXICAL_WEIGHT = 0.5
RERANK_DEPTH = 20
THREADS = 2
MIN_RECALL_GAIN = 0.02
MAX_P_VALUE = 0.05
MAX_P95_MS = 5000


class Searcher:
    """Hold the open models and indexes. Every search does its own full work."""
    def __init__(self, db, client, embedder, reranker):
        self.db, self.client, self.embedder, self.reranker = db, client, embedder, reranker

    def bm25(self, question, limit):
        return lexical(self.db, focused_query(question), limit)

    def semantic(self, question, limit):
        vector = encode(self.embedder, [question], query=True)[0]
        # Read a few extra points so equal scores at the cutoff go to the lower passage ID.
        points = self.client.query_points(
            COLLECTION, query=vector.tolist(), limit=limit + 10, with_payload=False,
            search_params=models.SearchParams(hnsw_ef=HNSW_EF, exact=False)).points
        return [point.id for point in sorted(points, key=lambda point: (-point.score, point.id))][:limit]

    def hybrid(self, question, limit):
        return fuse(self.bm25(question, CANDIDATES), self.semantic(question, CANDIDATES), LEXICAL_WEIGHT, limit)

    def rerank(self, question, ids):
        texts = ["\n".join(self.db.execute("SELECT title, passage FROM passages WHERE rowid=?", (key,)).fetchone())
                 for key in ids]
        scores = list(self.reranker.rerank(question, texts, batch_size=8))
        # The sort is stable, so equal scores keep the earlier order.
        return [key for _, key in sorted(zip(scores, ids, strict=True), key=lambda pair: -pair[0])]

    def search(self, method, question):
        if method == "A":
            return self.bm25(question, TOP_K)
        if method == "B":
            return self.semantic(question, TOP_K)
        if method == "C":
            return self.hybrid(question, TOP_K)
        first = self.hybrid if method == "D" else self.bm25
        return self.rerank(question, first(question, RERANK_DEPTH))[:TOP_K]


def run_all(searcher, questions):
    """Return rankings and times. `questions` holds only (ID, text) pairs, never labels."""
    names = list(METHODS)
    for name in names:
        searcher.search(name, questions[0][1])
    output = []
    for number, (question_id, text) in enumerate(questions):
        shift = number % len(names)
        entry = {"question_id": question_id, "rankings": {}, "ms": {}}
        for name in names[shift:] + names[:shift]:
            start = time.perf_counter()
            entry["rankings"][name] = searcher.search(name, text)
            entry["ms"][name] = (time.perf_counter() - start) * 1000
        output.append(entry)
        if (number + 1) % 10 == 0:
            print(f"Searched {number + 1} of {len(questions)} questions", flush=True)
    return output


def sign_test(better, worse):
    """Return the two-sided chance of a split at least this uneven if both sides were equally likely."""
    total = better + worse
    tail = sum(math.comb(total, count) for count in range(max(better, worse), total + 1))
    return min(1.0, 2 * tail / 2 ** total)


def compare(new, old):
    """Compare two lists of (recall, precision, average precision) for the same questions."""
    pairs = list(zip(new, old, strict=True))
    better = sum(a[0] > b[0] for a, b in pairs)
    worse = sum(a[0] < b[0] for a, b in pairs)
    left, right = summarize(new), summarize(old)
    return {"better": better, "worse": worse, "same": len(pairs) - better - worse,
            "sign_test_p": sign_test(better, worse),
            "recall_change": left["recall"] - right["recall"], "MAP_change": left["MAP"] - right["MAP"]}


def verdict(result, p95_ms):
    """Apply the four conditions of the rule."""
    significant = result["sign_test_p"] < MAX_P_VALUE
    conditions = {
        "recall_gain": result["recall_change"] >= MIN_RECALL_GAIN - 1e-12,
        "sign_test": result["better"] > result["worse"] and significant,
        "MAP_not_lower": result["MAP_change"] >= -1e-12,
        "P95_within_limit": p95_ms <= MAX_P95_MS,
    }
    return {"conditions": conditions, "beats": all(conditions.values()),
            "only_too_slow": not conditions["P95_within_limit"] and sum(conditions.values()) == 3,
            "significantly_worse": result["worse"] > result["better"] and significant}


def conclude(against_a, against_e):
    if against_a["beats"]:
        pipeline = "The pipeline is promising. Test it on a larger corpus next."
    elif against_a["only_too_slow"]:
        pipeline = "The pipeline ranks better but is too slow here."
    elif against_a["significantly_worse"]:
        pipeline = "BM25 is better here."
    else:
        pipeline = "No clear gain. Keep BM25."
    if against_a["beats"] and against_e["beats"]:
        qdrant = "Qdrant adds a gain that reranking alone does not give."
    elif against_a["beats"]:
        qdrant = "The gain cannot be credited to Qdrant. Reranking alone may explain it."
    elif against_e["beats"]:
        qdrant = "Qdrant improves reranked BM25, but the pipeline is not better than plain BM25. Keep BM25."
    else:
        qdrant = "No evidence that Qdrant helps here."
    if against_e["only_too_slow"]:
        qdrant += " D has a quality gain over E but is too slow here."
    if against_e["significantly_worse"]:
        qdrant += " Adding Qdrant made reranked results worse."
    return {"pipeline": pipeline, "qdrant": qdrant}


def score_all(entries, expected, doc_of):
    """Score finished rankings. `expected` maps a question ID to its reference documents."""
    scores = {name: [quality([{"doc_id": doc_of[key]} for key in entry["rankings"][name]],
                             expected[entry["question_id"]]) for entry in entries] for name in METHODS}
    times = {name: latency([entry["ms"][name] for entry in entries]) for name in METHODS}
    against = {f"{name}_vs_A": compare(scores[name], scores["A"]) for name in "BCDE"}
    against["D_vs_E"] = compare(scores["D"], scores["E"])
    verdicts = {pair: verdict(against[pair], times["D"]["p95"]) for pair in ("D_vs_A", "D_vs_E")}
    return {
        "methods": {name: {"name": label, **summarize(scores[name]), "ms": times[name]}
                    for name, label in METHODS.items()},
        "comparisons": against, "verdicts": verdicts,
        "conclusion": conclude(verdicts["D_vs_A"], verdicts["D_vs_E"]),
        "questions": [{"question_id": entry["question_id"], "recall": {n: scores[n][i][0] for n in METHODS},
                       "average_precision": {n: scores[n][i][2] for n in METHODS},
                       "ms": {n: round(entry["ms"][n], 2) for n in METHODS}}
                      for i, entry in enumerate(entries)],
    }


def read_questions():
    with (OUTPUT / "questions.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "score"))
    args = parser.parse_args()
    selection = json.loads((OUTPUT / "selection.json").read_text(encoding="utf-8"))
    rows = read_questions()
    with closing(open_db(DATABASE)) as db:
        if args.command == "run":
            if RANKINGS.exists():
                raise SystemExit(f"{RANKINGS} exists. The rule allows one run.")
            client = QdrantClient(url=URL, timeout=60)
            info = client.get_collection(COLLECTION)
            if not info.points_count == info.indexed_vectors_count == selection["passages"]:
                raise SystemExit("The Qdrant index is incomplete")
            options = dict(cache_dir="data/model-cache", threads=THREADS)
            searcher = Searcher(db, client, TextEmbedding(MODEL, **options), TextCrossEncoder(RERANKER, **options))
            entries = run_all(searcher, [(row["question_id"], row["question"]) for row in rows])
            RANKINGS.write_text(json.dumps(entries) + "\n", encoding="utf-8")
            print(f"Saved {len(entries)} questions")
            return
        doc_of = dict(db.execute("SELECT rowid, doc_id FROM passages"))
    entries = json.loads(RANKINGS.read_text(encoding="utf-8"))
    result = score_all(entries, {row["question_id"]: set(row["expected_doc_ids"]) for row in rows}, doc_of)
    settings = dict(embedding=MODEL, reranker=RERANKER, returned=TOP_K, fusion_candidates=CANDIDATES,
                    lexical_weight=LEXICAL_WEIGHT, rerank_depth=RERANK_DEPTH, hnsw_ef=HNSW_EF, threads=THREADS)
    result = {"rule": RULE, "split": "development", "selection": selection, "settings": settings, **result}
    RESULTS.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "questions"}, indent=2))


if __name__ == "__main__":
    main()
