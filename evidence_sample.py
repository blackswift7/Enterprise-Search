"""Prepare the official release subset and a fixed, previously unused question sample."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from question_planner import plan_question

DIRECTORY = Path("data")
SLICES = {
    "confluence": 2,
    "fireflies": 3,
    "github": 2,
    "jira": 2,
}


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        yield from (json.loads(line) for line in file if line.strip())


def stable_order(row):
    return hashlib.sha256(row["question_id"].encode("utf-8")).digest()


def export_documents(path):
    ids = set()
    with path.open("w", encoding="utf-8") as output:
        for source, count in SLICES.items():
            for slice_number in range(1, count + 1):
                name = DIRECTORY / f"{source}_slice_{slice_number:04}.zip"
                with ZipFile(name) as archive:
                    for member in archive.infolist():
                        if member.is_dir() or not member.filename.endswith(".txt"):
                            continue
                        doc_id, slug = PurePosixPath(member.filename).stem.split("__", maxsplit=1)
                        if doc_id in ids:
                            continue
                        content = archive.read(member).decode("utf-8-sig")
                        if not content.strip():
                            continue
                        first_line = content.lstrip().splitlines()[0].lstrip("# ").strip()
                        title = first_line if 0 < len(first_line) <= 160 else slug.replace("-", " ")
                        output.write(json.dumps(dict(doc_id=doc_id, source_type=source, title=title,
                                                     content=content), ensure_ascii=False) + "\n")
                        ids.add(doc_id)
    return ids


def main():
    ids = export_documents(DIRECTORY / "evidence-release-documents.jsonl")
    prior = {
        row["question_id"]
        for file in ("planner-official.jsonl", "pilot-questions.jsonl")
        for row in read_rows(DIRECTORY / file)
    }
    groups = {"multipart": [], "single": []}
    for row in read_rows(DIRECTORY / "questions.jsonl"):
        expected = set(row.get("expected_doc_ids") or [])
        if row["question_id"] in prior or not expected or not expected <= ids:
            continue
        plan = plan_question(row["question"])
        if plan:
            groups["multipart" if len(plan) > 1 else "single"].append(row)
    budgets = {"multipart": 10, "single": 10}
    selected = [row for group, rows in groups.items()
                for row in sorted(rows, key=stable_order)[:budgets[group]]]
    if not selected:
        raise ValueError("No unused questions have all referenced documents in the release subset")
    with (DIRECTORY / "evidence-holdout.jsonl").open("w", encoding="utf-8") as output:
        for row in selected:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"documents": len(ids), "eligible": {key: len(rows) for key, rows in groups.items()},
                      "selected": [row["question_id"] for row in selected]}))


if __name__ == "__main__":
    main()
