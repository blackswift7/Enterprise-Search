"""Freeze fresh official time-related questions outside prior answer samples."""
import json
import re

from evidence_sample import DIRECTORY, read_rows, stable_order
from time_evidence import time_evidence_plan
from verifier_validation_sample import PRIOR_SAMPLES

TIME = re.compile(r"\b(?:retention|how long|wait time|window|grace|ttl|turnaround|timeout|lead time)\b", re.I)


def main():
    indexed = {row["doc_id"] for row in read_rows(DIRECTORY / "evidence-release-documents.jsonl")}
    excluded = {row["question_id"] for name in (*PRIOR_SAMPLES, "verifier-validation", "completeness-holdout")
                for row in read_rows(DIRECTORY / f"{name}.jsonl")}
    exact, related, partial = [], [], []
    for row in read_rows(DIRECTORY / "questions.jsonl"):
        expected = set(row.get("expected_doc_ids") or [])
        if row["question_id"] in excluded or not TIME.search(row["question"]) or not expected & indexed:
            continue
        if not expected <= indexed:
            partial.append(row)
        elif time_evidence_plan(row["question"]):
            exact.append(row)
        else:
            related.append(row)
    questions = sorted(exact, key=stable_order) + sorted(related, key=stable_order)
    questions += sorted(partial, key=stable_order)[:4]
    with (DIRECTORY / "time-evidence-holdout.jsonl").open("w", encoding="utf-8") as file:
        for row in questions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"selected": len(questions), "explicit_comparisons": len(exact),
                      "partial": min(4, len(partial))}))


if __name__ == "__main__":
    main()
