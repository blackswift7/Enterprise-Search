"""Embed the version 2 passages, load them into local Qdrant, and check it against FAISS.

Start Qdrant first (see QDRANT_COMMAND). The commands are: time, embed, load, check.
"""
import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from v2_corpus import OUTPUT, order
from vector_search import DIMENSIONS, MODEL, TOP_K, fingerprint, latency, open_db

DATABASE = OUTPUT / "passages.sqlite"
VECTORS = OUTPUT / "vectors"
COLLECTION = "enterprise_search_v2"
URL = "http://127.0.0.1:6333"
QDRANT_COMMAND = """docker run -d --name enterprise-search-qdrant -p 127.0.0.1:6333:6333 \\
  -e QDRANT__TELEMETRY_DISABLED=true -v enterprise-search-v2:/qdrant/storage qdrant/qdrant:v1.21.0"""
CHUNK = 128
SAMPLE = 200
CHECK_QUERIES = 100
TIE = 1e-5


def passages(db):
    """Return (rowid, doc_id, source_type, title, passage, ordinal) in rowid order."""
    return db.execute("""SELECT rowid, doc_id, source_type, title, passage, ordinal
                         FROM passages ORDER BY rowid""").fetchall()


def embed_text(row):
    return f"{row[3]}\n{row[4]}"


def encode(model, texts, query=False):
    """Embed similar lengths together to reduce padding, then restore the input order."""
    positions = sorted(range(len(texts)), key=lambda position: len(texts[position]))
    embed = model.query_embed if query else model.passage_embed
    vectors = np.empty((len(texts), DIMENSIONS), dtype=np.float32)
    ordered = [texts[position] for position in positions]
    for position, vector in zip(positions, embed(ordered, batch_size=8), strict=True):
        vectors[position] = vector
    faiss.normalize_L2(vectors)
    return vectors


def embed_all(model, rows, directory, origin):
    """Save one file per chunk. A later run skips every chunk that is already complete."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "origin.json"
    expected = {"passages_sha256": origin, "model": MODEL, "chunk": CHUNK}
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"{directory} belongs to another corpus or model. Remove it first.")
    else:
        marker.write_text(json.dumps(expected), encoding="utf-8")
    created = 0
    for start in range(0, len(rows), CHUNK):
        path = directory / f"{start:06}.npy"
        if path.exists():
            continue
        vectors = encode(model, [embed_text(row) for row in rows[start:start + CHUNK]])
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.save(file, vectors)
        temporary.replace(path)
        created += len(vectors)
        print(f"Saved {min(start + CHUNK, len(rows)):,} of {len(rows):,} passages", flush=True)
    return created


def load_vectors(rows, directory, origin):
    if json.loads((directory / "origin.json").read_text(encoding="utf-8"))["passages_sha256"] != origin:
        raise ValueError("The vectors belong to another passage database")
    vectors = np.concatenate([np.load(directory / f"{start:06}.npy")
                              for start in range(0, len(rows), CHUNK)])
    if vectors.shape != (len(rows), DIMENSIONS):
        raise ValueError("The vectors are incomplete. Run embed again.")
    return vectors


def load_qdrant(client, rows, vectors):
    """Replace the collection. The point ID is the SQLite rowid, so both indexes agree."""
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
        # The default thresholds could leave a collection this small without an HNSW index.
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, full_scan_threshold=1000),
        optimizers_config=models.OptimizersConfigDiff(default_segment_number=1, indexing_threshold=1000))
    for start in range(0, len(rows), 256):
        client.upsert(COLLECTION, wait=True, points=[
            models.PointStruct(id=row[0], vector=vector.tolist(), payload=dict(
                doc_id=row[1], source_type=row[2], title=row[3], passage=row[4], ordinal=row[5]))
            for row, vector in zip(rows[start:start + 256], vectors[start:start + 256], strict=True)])


def wait_for_index(client, seconds=60):
    deadline = time.monotonic() + seconds
    while True:
        info = client.get_collection(COLLECTION)
        if info.status == models.CollectionStatus.GREEN and info.indexed_vectors_count:
            return info
        if time.monotonic() > deadline:
            raise TimeoutError(f"Qdrant did not finish its index: {info.status}, {info.indexed_vectors_count}")
        time.sleep(0.5)


def search_qdrant(client, vector, limit=TOP_K, exact=False):
    points = client.query_points(COLLECTION, query=vector.tolist(), limit=limit, with_payload=False,
                                 search_params=models.SearchParams(exact=exact)).points
    return [(point.id, point.score) for point in points]


def same_results(left, right, tolerance=TIE):
    """Compare rankings. Different IDs are allowed only where the scores are tied."""
    if len(left) != len(right):
        return False
    if any(abs(a[1] - b[1]) > tolerance for a, b in zip(left, right)):
        return False
    lowest = min((score for _, score in left), default=0)
    for ranking, other in ((left, right), (right, left)):
        others = dict(other)
        for passage_id, score in ranking:
            # An ID may be missing only if it ties with the last place.
            if abs(score - others.get(passage_id, lowest)) > tolerance:
                return False
    return True


def check(client, model, rows, vectors):
    """Search document titles, not benchmark questions, so no quality result is seen early."""
    # Many documents share a title, so remove repeats before choosing.
    queries = sorted({row[3] for row in rows}, key=order)[:CHECK_QUERIES]
    index = faiss.IndexIDMap(faiss.IndexFlatIP(DIMENSIONS))
    index.add_with_ids(vectors, np.asarray([row[0] for row in rows], dtype=np.int64))
    same_ids = same = 0
    overlap, times = [], {"exact": [], "hnsw": []}
    for vector in encode(model, queries, query=True):
        scores, ids = index.search(vector[None], TOP_K)
        reference = [(int(key), float(score)) for key, score in zip(ids[0], scores[0])]
        found = {}
        for name in times:
            start = time.perf_counter()
            found[name] = search_qdrant(client, vector, exact=name == "exact")
            times[name].append((time.perf_counter() - start) * 1000)
        same_ids += [key for key, _ in found["exact"]] == [key for key, _ in reference]
        same += same_results(found["exact"], reference)
        overlap.append(len({key for key, _ in found["hnsw"]} & {key for key, _ in reference}) / TOP_K)
    return {"queries": len(queries), "exact_identical_order": same_ids, "exact_same_allowing_ties": same,
            "hnsw_mean_overlap": float(np.mean(overlap)), "hnsw_worst_overlap": min(overlap),
            "qdrant_ms": {name: latency(values) for name, values in times.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("time", "embed", "load", "check"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    with closing(open_db(DATABASE)) as db:
        rows = passages(db)
    origin = fingerprint(DATABASE)
    if args.command != "load":
        model = TextEmbedding(MODEL, cache_dir="data/model-cache", threads=args.threads)
    if args.command == "time":
        sample = sorted(rows, key=lambda row: order(str(row[0])))[:SAMPLE]
        encode(model, ["warm up"])
        start = time.perf_counter()
        encode(model, [embed_text(row) for row in sample])
        seconds = time.perf_counter() - start
        result = {"sample": len(sample), "seconds": round(seconds, 1),
                  "passages_per_second": round(len(sample) / seconds, 2), "passages": len(rows),
                  "estimated_minutes": round(len(rows) * seconds / len(sample) / 60, 1)}
    elif args.command == "embed":
        start = time.perf_counter()
        created = embed_all(model, rows, VECTORS, origin)
        result = {"new_vectors": created, "minutes": round((time.perf_counter() - start) / 60, 1)}
    else:
        vectors = load_vectors(rows, VECTORS, origin)
        client = QdrantClient(url=URL, timeout=60)
        if args.command == "load":
            load_qdrant(client, rows, vectors)
            info = wait_for_index(client)
            result = {"points": info.points_count, "in_hnsw_index": info.indexed_vectors_count,
                      "status": info.status.value}
        else:
            result = check(client, model, rows, vectors)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
