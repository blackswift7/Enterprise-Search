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
from contextlib import closing
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
TOP_K = 10
CANDIDATES = 40
RRF_K = 60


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


def fuse(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, passage_id in enumerate(ranking, start=1):
            scores[passage_id] = scores.get(passage_id, 0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda passage_id: (-scores[passage_id], passage_id))[:TOP_K]


def retrieve(db, index, model, question, mode):
    if mode == "lexical":
        ids = lexical(db, question, TOP_K)
    elif mode == "semantic":
        ids = semantic(index, model, question, TOP_K)
    else:
        ids = fuse(lexical(db, question, CANDIDATES),
                   semantic(index, model, question, CANDIDATES))
    fields = ("doc_id", "source_type", "title", "passage", "ordinal")
    return [dict(zip(fields, db.execute(
        "SELECT doc_id, source_type, title, passage, ordinal FROM passages WHERE rowid=?",
        (passage_id,)).fetchone())) for passage_id in ids]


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


def evaluate(db, index, model, path, mode):
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if not rows:
        raise ValueError("No evaluation questions")
    coverage = {row[0] for row in db.execute("SELECT id FROM indexed_documents")}
    full_scores, scores, times = [], [], []
    # Exclude model startup and one warm-up query from per-request timings.
    retrieve(db, index, model, rows[0]["question"], mode)
    for row in rows:
        start = time.perf_counter()
        hits = retrieve(db, index, model, row["question"], mode)
        times.append((time.perf_counter() - start) * 1000)
        expected = set(row.get("expected_doc_ids") or [])
        if expected:
            score = quality(hits, expected)
            scores.append(score)
            if expected <= coverage:
                full_scores.append(score)
    times.sort()
    return {
        "mode": mode, "questions": len(rows), "scored": len(scores),
        "fullyCovered": len(full_scores), "all": summarize(scores),
        "covered": summarize(full_scores),
        "retrievalMs": {f"p{p}": times[math.ceil(len(times) * p / 100) - 1] for p in (95, 99)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "search", "evaluate"))
    parser.add_argument("database", type=Path)
    parser.add_argument("input", nargs="?")
    parser.add_argument("--mode", choices=("lexical", "semantic", "hybrid"), default="lexical")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command != "build" and not args.input:
        parser.error("search needs a query and evaluate needs a questions file")

    faiss.omp_set_num_threads(args.threads)
    model = None
    if args.command == "build" or args.mode != "lexical":
        model = TextEmbedding(MODEL, cache_dir="data/model-cache", threads=args.threads)
    vector_path = args.database.with_suffix(".vectors.sqlite")
    with closing(open_db(args.database)) as db:
        if args.command == "build":
            result = build(db, args.database, vector_path, model)
        else:
            index = load_index(vector_path, args.database) if model else None
            if args.command == "search":
                result = retrieve(db, index, model, args.input, args.mode)
            else:
                result = evaluate(db, index, model, Path(args.input), args.mode)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
