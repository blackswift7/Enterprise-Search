import argparse
import hashlib
import itertools
import json
import math
import re
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
TOP_K = 10
CANDIDATES = 40
RRF_K = 60
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


def open_db(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def encode(model, texts, query=False):
    embed = model.query_embed if query else model.passage_embed
    vectors = np.ascontiguousarray(list(embed(texts, batch_size=32)), dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def build(db, path, vector_path, model):
    origin = fingerprint(path)
    index = faiss.IndexIDMap(faiss.IndexFlatIP(DIMENSIONS))
    rows = db.execute("SELECT rowid, title, passage FROM passages ORDER BY rowid")
    batch_number = 0
    while batch := list(itertools.islice(rows, 128)):
        ids = np.asarray([row[0] for row in batch], dtype=np.int64)
        vectors = encode(model, [f"{title}\n{passage}" for _, title, passage in batch])
        index.add_with_ids(vectors, ids)
        batch_number += 1
        if batch_number % 25 == 0:
            print(f"Embedded {index.ntotal:,} passages", file=sys.stderr, flush=True)
    if not index.ntotal:
        raise ValueError("No passages to index")
    if origin != fingerprint(path):
        raise ValueError("The passage database changed during indexing. Rebuild the vector index.")
    with tempfile.NamedTemporaryFile(dir=vector_path.parent, suffix=".sqlite.tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        # Keep the index and its origin together so readers cannot use a stale ID mapping.
        with closing(sqlite3.connect(temporary)) as store, store:
            store.execute("CREATE TABLE vector_index (origin TEXT, model TEXT, payload BLOB)")
            store.execute("INSERT INTO vector_index VALUES (?, ?, ?)",
                          (origin, MODEL, faiss.serialize_index(index).tobytes()))
        temporary.replace(vector_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"model": MODEL, "dimensions": DIMENSIONS, "vectors": index.ntotal}


def load_index(vector_path, source_path):
    with closing(open_db(vector_path)) as store:
        origin, model, payload = store.execute("SELECT origin, model, payload FROM vector_index").fetchone()
    if origin != fingerprint(source_path) or model != MODEL:
        raise ValueError("Vector index does not match the passage database and model. Rebuild it.")
    return faiss.deserialize_index(np.frombuffer(payload, dtype=np.uint8))


def lexical(db, question, limit):
    terms = list(dict.fromkeys(re.findall(r"[^\W_]+", question.lower())))
    if not terms:
        return []
    query = " OR ".join(f'"{term}"' for term in terms)
    return [row[0] for row in db.execute(
        """SELECT rowid FROM passages WHERE passages MATCH ?
           ORDER BY bm25(passages, 0, 0, 2, 1, 0), rowid LIMIT ?""", (query, limit))]


def semantic(index, model, question, limit):
    _, ids = index.search(encode(model, [question], query=True), limit)
    return [int(value) for value in ids[0] if value >= 0]


def fuse(lexical_ids, semantic_ids, lexical_weight=0.5, limit=TOP_K):
    scores = {}
    for ranking, weight in ((lexical_ids, lexical_weight), (semantic_ids, 1 - lexical_weight)):
        if weight == 0:
            continue
        for rank, passage_id in enumerate(ranking, start=1):
            scores[passage_id] = scores.get(passage_id, 0) + weight / (RRF_K + rank)
    return sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))[:limit]


def retrieve(db, index, model, question, mode, *, lexical_weight=0.5,
             reranker=None, rerank_depth=0, rerank_times=None):
    limit = rerank_depth or TOP_K
    if mode == "lexical":
        ids = lexical(db, question, limit)
    elif mode == "semantic":
        ids = semantic(index, model, question, limit)
    else:
        candidate_count = max(CANDIDATES, limit)
        ids = fuse(lexical(db, question, candidate_count),
                   semantic(index, model, question, candidate_count), lexical_weight, limit)
    fields = ("rowid", "doc_id", "source_type", "title", "passage", "ordinal")
    hits = [dict(zip(fields, db.execute(
        "SELECT rowid, doc_id, source_type, title, passage, ordinal FROM passages WHERE rowid=?",
        (passage_id,)).fetchone())) for passage_id in ids]
    if reranker and hits:
        start = time.perf_counter()
        texts = [f'{hit["title"]}\n{hit["passage"]}' for hit in hits]
        scores = list(reranker.rerank(question, texts, batch_size=8))
        hits = [hit for _, hit in sorted(zip(scores, hits, strict=True),
                                         key=lambda pair: pair[0], reverse=True)]
        if rerank_times is not None:
            rerank_times.append((time.perf_counter() - start) * 1000)
    return hits[:TOP_K]


def quality(hits, expected):
    docs = list(dict.fromkeys(hit["doc_id"] for hit in hits))
    found = 0
    precision_sum = 0
    for rank, doc in enumerate(docs, start=1):
        if doc in expected:
            found += 1
            precision_sum += found / rank
    return (found / len(expected), found / max(1, len(docs)), precision_sum / len(expected))


def summarize(scores):
    names = ("recall", "precision", "MAP")
    return dict(zip(names, np.mean(scores, axis=0).tolist())) if scores else dict.fromkeys(names)


def latency(times):
    ordered = sorted(times)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None
            for p in (50, 95, 99)}


def evaluate(db, index, model, path, mode, *, lexical_weight, reranker, rerank_depth):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError("No evaluation questions")
    coverage = {row[0] for row in db.execute("SELECT id FROM indexed_documents")}
    full_scores, scores, times = [], [], []
    category_scores = defaultdict(list)
    rerank_times = []
    options = dict(lexical_weight=lexical_weight, reranker=reranker, rerank_depth=rerank_depth)
    # Exclude model startup and one warm-up query from per-request timings.
    retrieve(db, index, model, rows[0]["question"], mode, **options)
    for row in rows:
        start = time.perf_counter()
        hits = retrieve(db, index, model, row["question"], mode, rerank_times=rerank_times, **options)
        times.append((time.perf_counter() - start) * 1000)
        expected = set(row.get("expected_doc_ids") or [])
        if expected:
            score = quality(hits, expected)
            scores.append(score)
            category_scores[row.get("question_type") or "unknown"].append(score)
            if expected <= coverage:
                full_scores.append(score)
    return {
        "mode": mode, "questions": len(rows), "scored": len(scores),
        "lexicalWeight": lexical_weight if mode == "hybrid" else None,
        "reranker": RERANKER if reranker else None, "rerankDepth": rerank_depth,
        "fullyCovered": len(full_scores), "all": summarize(scores),
        "covered": summarize(full_scores),
        "byQuestionType": {category: {"scored": len(values), **summarize(values)}
                           for category, values in sorted(category_scores.items())},
        "retrievalMs": latency(times),
        "rerankingMs": latency(rerank_times) if reranker else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "search", "evaluate"))
    parser.add_argument("database", type=Path)
    parser.add_argument("input", nargs="?")
    parser.add_argument("--mode", choices=("lexical", "semantic", "hybrid"), default="lexical")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--lexical-weight", type=float, default=0.5)
    parser.add_argument("--rerank-depth", type=int, default=0)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not 0 <= args.lexical_weight <= 1:
        parser.error("--lexical-weight must be between zero and one")
    if args.rerank_depth != 0 and args.rerank_depth < TOP_K:
        parser.error("--rerank-depth must be zero or at least ten")
    if args.command != "build" and not args.input:
        parser.error("search needs a query and evaluate needs a questions file")

    faiss.omp_set_num_threads(args.threads)
    model = None
    if args.command == "build" or args.mode != "lexical":
        model = TextEmbedding(MODEL, cache_dir="data/model-cache", threads=args.threads)
    reranker = None
    if args.command != "build" and args.rerank_depth:
        reranker = TextCrossEncoder(RERANKER, cache_dir="data/model-cache", threads=args.threads)
    options = dict(lexical_weight=args.lexical_weight, reranker=reranker, rerank_depth=args.rerank_depth)
    vector_path = args.database.with_suffix(".vectors.sqlite")
    with closing(open_db(args.database)) as db:
        if args.command == "build":
            result = build(db, args.database, vector_path, model)
        else:
            index = load_index(vector_path, args.database) if model else None
            if args.command == "search":
                result = retrieve(db, index, model, args.input, args.mode, **options)
            else:
                result = evaluate(db, index, model, Path(args.input), args.mode, **options)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
