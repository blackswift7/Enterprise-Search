"""Choose the fixed version 2 corpus: development references plus hash-chosen documents.

The choice depends only on hashes of IDs and on document lengths. No search runs here.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from release_corpus import ARCHIVE_SHA256, document_title
from split_benchmark import MANIFEST

DIRECTORY = Path("data")
OUTPUT = DIRECTORY / "v2"
SALT = "enterprise-search-v2:"
TARGET_PASSAGES = 10_000
MAX_REFERENCE_PASSAGES = 5_000
SIZE, OVERLAP = 160, 30
QUESTION_ID = re.compile(rb'"question_id"\s*:\s*"(qst_\d+)"')


def order(value):
    """Return a repeatable pseudo-random sort key."""
    return hashlib.sha256((SALT + value).encode("utf-8")).digest()


def development_questions(path, manifest=MANIFEST):
    """Parse only development rows. Other rows are skipped after reading their ID."""
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != frozen["questions_sha256"]:
        raise ValueError("questions.jsonl differs from the file used to freeze the split")
    wanted = set(frozen["splits"]["development"])
    rows = []
    for line in payload.splitlines():
        found = QUESTION_ID.search(line)
        if found and found[1].decode() in wanted:
            rows.append(json.loads(line))
    if {row["question_id"] for row in rows} != wanted:
        raise ValueError("Some development questions are missing")
    return rows


def passage_count(text):
    """Count the passages that search.mjs will create from this text."""
    words = len(text.split())
    if not words:
        return 0
    return 1 if words <= SIZE else 1 + -(-(words - SIZE) // (SIZE - OVERLAP))


def choose(questions, doc_ids, count, target=TARGET_PASSAGES, reference_limit=MAX_REFERENCE_PASSAGES):
    """Return chosen questions, their references, and all document IDs in hash order.

    `count` maps a document ID to its number of passages.
    """
    chosen, references, reference_passages = [], set(), 0
    for row in sorted(questions, key=lambda row: order(row["question_id"])):
        new = set(row["expected_doc_ids"] or []) - references
        if not row["expected_doc_ids"]:
            continue
        size = sum(map(count, new))
        if reference_passages + size > reference_limit:
            break
        chosen.append(row)
        references |= new
        reference_passages += size
    documents, total = set(references), reference_passages
    for doc_id in sorted(set(doc_ids) - references, key=order):
        if total >= target:
            break
        documents.add(doc_id)
        total += count(doc_id)
    # Mix references with the other documents, so file position reveals nothing.
    return chosen, references, sorted(documents, key=order)


def fingerprint(questions, documents):
    ids = [row["question_id"] for row in questions] + ["--"] + documents
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, default=DIRECTORY / "all_documents.zip")
    parser.add_argument("--questions", type=Path, default=DIRECTORY / "questions.jsonl")
    args = parser.parse_args()
    with args.archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The archive is not the official v1.0.0 all_documents.zip")
    questions = development_questions(args.questions)
    with ZipFile(args.archive) as archive:
        members = {}
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if not member.is_dir() and path.suffix == ".txt":
                members.setdefault(path.stem.split("__", maxsplit=1)[0], (member, path))
        texts = {}

        def read(doc_id):
            if doc_id not in texts:
                texts[doc_id] = archive.read(members[doc_id][0]).decode("utf-8-sig")
            return texts[doc_id]

        chosen, references, documents = choose(questions, members, lambda doc: passage_count(read(doc)))
        rows = []
        for doc_id in documents:
            path = members[doc_id][1]
            if not texts[doc_id].strip():
                continue
            title = document_title(texts[doc_id], path.stem.split("__", maxsplit=1)[1])
            rows.append(dict(doc_id=doc_id, source_type=path.parts[0], title=title, content=texts[doc_id]))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_rows(OUTPUT / "documents.jsonl", rows)
    write_rows(OUTPUT / "questions.jsonl", chosen)
    summary = {
        "development_questions": len(questions),
        "with_references": sum(bool(row["expected_doc_ids"]) for row in questions),
        "chosen_questions": len(chosen), "documents": len(rows), "reference_documents": len(references),
        "passages": sum(passage_count(row["content"]) for row in rows),
        "reference_passages": sum(passage_count(texts[doc]) for doc in references),
        "selection_sha256": fingerprint(chosen, [row["doc_id"] for row in rows]),
    }
    (OUTPUT / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
