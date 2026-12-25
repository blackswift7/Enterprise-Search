"""Select a fresh official question sample for answer verification."""
import json

from evidence_sample import DIRECTORY, read_rows, stable_order
from question_planner import plan_question


def main():
    indexed = {row["doc_id"] for row in read_rows(DIRECTORY / "evidence-release-documents.jsonl")}
    excluded = {row["question_id"] for file in (
        "planner-official.jsonl", "pilot-questions.jsonl", "evidence-holdout.jsonl"
    ) for row in read_rows(DIRECTORY / file)}
    multipart, single = [], []
    for row in read_rows(DIRECTORY / "questions.jsonl"):
        expected = set(row.get("expected_doc_ids") or [])
        if row["question_id"] in excluded or not expected or not expected <= indexed:
            continue
        plan = plan_question(row["question"])
        if plan:
            (multipart if len(plan) > 1 else single).append(row)
    if min(len(multipart), len(single)) < 8:
        raise ValueError("The fixed release subset needs eight unused cases per question group")
    selected = sorted(multipart, key=stable_order)[:8] + sorted(single, key=stable_order)[:8]
    path = DIRECTORY / "verification-holdout.jsonl"
    with path.open("w", encoding="utf-8") as file:
        for row in selected:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"selected": [row["question_id"] for row in selected]}))


if __name__ == "__main__":
    main()
