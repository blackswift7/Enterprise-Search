"""Reorder passages by how well a larger window of their document matches the question.

A long question can match words spread across several short passages without
matching any one of them strongly. A companion index ranks 640-word windows, and
the resulting document order is fused with the passage order. The reader still
receives the short passages. Run this file to build the index.
"""
import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from vector_search import RRF_K, open_db

WINDOW_WORDS = 640
OVERLAP_WORDS = 30
WINDOWS = 200
DOCUMENTS = 50


def companion_path(database):
    return database.with_suffix(".windows.sqlite")


def windows(text):
    words = text.split()
    for start in range(0, len(words), WINDOW_WORDS - OVERLAP_WORDS):
        yield " ".join(words[start:start + WINDOW_WORDS])
        if start + WINDOW_WORDS >= len(words):
            break


def build(database, documents):
    """Index the large windows of every document that has passages in `database`."""
    target = companion_path(database)
    temporary = target.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    with closing(open_db(database)) as source:
        missing = {doc_id for doc_id, in source.execute("SELECT id FROM indexed_documents")}
    with closing(sqlite3.connect(temporary)) as db:
        # The passage index already stores the text, so this index keeps only its word lists.
        db.execute("CREATE VIRTUAL TABLE window_text USING fts5(title, content, content='')")
        db.execute("CREATE TABLE windows (id INTEGER PRIMARY KEY, doc_id TEXT)")
        documents_indexed = windows_indexed = 0
        with documents.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line) if line.strip() else None
                if not row or row["doc_id"] not in missing:
                    continue
                missing.remove(row["doc_id"])
                documents_indexed += 1
                for text in windows(row["content"]):
                    windows_indexed += 1
                    db.execute("INSERT INTO windows VALUES (?, ?)", (windows_indexed, row["doc_id"]))
                    db.execute("INSERT INTO window_text(rowid, title, content) VALUES (?, ?, ?)",
                               (windows_indexed, row.get("title") or "", text))
        if missing:
            raise ValueError(f"{len(missing)} indexed documents are missing from {documents}")
        db.commit()
    temporary.replace(target)
    return {"documents": documents_indexed, "windows": windows_indexed, "path": str(target)}


def ranked_documents(companion, query):
    """Return document IDs in the order of their best window for a query of plain words."""
    if not query:
        return []
    match = " OR ".join(f'"{term}"' for term in query.split())
    rows = companion.execute(
        """SELECT doc_id FROM window_text JOIN windows ON id = window_text.rowid
           WHERE window_text MATCH ? ORDER BY bm25(window_text, 2, 1), id LIMIT ?""", (match, WINDOWS))
    return list(dict.fromkeys(doc_id for doc_id, in rows))[:DOCUMENTS]


def boost_by_document(hits, documents):
    """Fuse each passage's own rank with the rank of the document it belongs to."""
    document_rank = {doc_id: rank for rank, doc_id in enumerate(documents, start=1)}

    def score(item):
        rank, hit = item
        bonus = document_rank.get(hit["doc_id"])
        return 1 / (RRF_K + rank) + (1 / (RRF_K + bonus) if bonus else 0)

    # The sort is stable, so ties keep their passage order.
    return [hit for _, hit in sorted(enumerate(hits, start=1), key=score, reverse=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("database", type=Path, help="Existing passage index")
    parser.add_argument("documents", type=Path, help="The JSON Lines corpus used to build that index")
    args = parser.parse_args()
    start = time.perf_counter()
    result = build(args.database, args.documents)
    print(json.dumps({**result, "seconds": round(time.perf_counter() - start, 1)}, indent=2))


if __name__ == "__main__":
    main()
