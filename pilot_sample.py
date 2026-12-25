"""Build a small, deliberately reference-covered retrieval pilot from the export."""
import hashlib
import json
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def key(value):
    return hashlib.sha256(value.encode("utf-8")).digest()


def write(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    directory = Path("data")
    documents = rows(directory / "documents.jsonl")
    questions = rows(directory / "questions.jsonl")
    by_id = {row["doc_id"]: row for row in documents}
    covered = []
    for row in questions:
        references = set(row.get("expected_doc_ids") or [])
        if references and references <= by_id.keys():
            covered.append(row)
    covered.sort(key=lambda row: key(row["question_id"]))
    selected = covered[:20]
    if len(selected) != 20:
        raise ValueError("The pilot needs 20 fully covered questions")
    gold = {doc_id for row in selected for doc_id in row["expected_doc_ids"]}
    background = sorted(by_id.keys() - gold, key=key)[:40]
    included = gold.union(background)
    write(directory / "pilot-documents.jsonl", [row for row in documents if row["doc_id"] in included])
    write(directory / "pilot-questions.jsonl", selected)
    print(json.dumps({"documents": len(included), "reference_documents": len(gold),
                      "background_documents": len(background), "questions": len(selected)}))


if __name__ == "__main__":
    main()
