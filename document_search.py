"""Reorder passages by how well their whole document matches the question.

A long question can match words spread across a document without matching any
single passage strongly. A companion index ranks complete documents, and that
ranking is fused with the passage ranking. Run this file to build the index.
"""
import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from vector_search import RRF_K, open_db

DOCUMENTS = 50


def companion_path(database):
    return database.with_suffix(".documents.sqlite")


def build(database, documents):
    """Index the full text of every document that has passages in `database`."""
    target = companion_path(database)
    temporary = target.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    with closing(open_db(database)) as source:
        missing = {doc_id for doc_id, in source.execute("SELECT id FROM indexed_documents")}
    with closing(sqlite3.connect(temporary)) as db:
        # The passage index already stores the text, so this index keeps only its word lists.
        db.execute("CREATE VIRTUAL TABLE document_text USING fts5(title, content, content='')")
        db.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, doc_id TEXT)")
        indexed = 0
        with documents.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line) if line.strip() else None
                if not row or row["doc_id"] not in missing:
                    continue
                missing.remove(row["doc_id"])
                indexed += 1
                db.execute("INSERT INTO documents VALUES (?, ?)", (indexed, row["doc_id"]))
                db.execute("INSERT INTO document_text(rowid, title, content) VALUES (?, ?, ?)",
                           (indexed, row.get("title") or "", row["content"]))
        if missing:
            raise ValueError(f"{len(missing)} indexed documents are missing from {documents}")
        db.commit()
    temporary.replace(target)
    return {"documents": indexed, "path": str(target)}


def ranked_documents(companion, query):
    """Return the best document IDs for a query of plain words."""
    if not query:
        return []
    match = " OR ".join(f'"{term}"' for term in query.split())
    return [doc_id for doc_id, in companion.execute(
        """SELECT doc_id FROM document_text JOIN documents ON id = document_text.rowid
           WHERE document_text MATCH ? ORDER BY bm25(document_text, 2, 1), id LIMIT ?""",
        (match, DOCUMENTS))]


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
