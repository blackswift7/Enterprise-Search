"""Select reproducible official evaluation questions against the imported corpus."""
import json
from pathlib import Path

from question_planner import plan_question


def rows(path):
    with path.open(encoding="utf-8") as file:
        yield from (json.loads(line) for line in file if line.strip())


def main():
    directory = Path("data")
    indexed = {row["doc_id"] for row in rows(directory / "documents.jsonl")}
    prior_ids = {row["question_id"] for row in rows(directory / "pilot-questions.jsonl")
                 if row["question_type"] == "basic"}
    target = directory / "planner-official.jsonl"
    with target.open("w", encoding="utf-8") as output:
        for row in rows(directory / "questions.jsonl"):
            gold = set(row.get("expected_doc_ids") or [])
            plan = plan_question(row["question"])
            if (row["question_type"] == "info_not_found" or row["question_id"] in prior_ids
                    or (gold and gold <= indexed and (plan is None or len(plan) > 1))):
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
