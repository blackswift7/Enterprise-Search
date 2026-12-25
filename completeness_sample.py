"""Freeze an unused official sample for the completeness comparison."""
import json

from answer_completeness import time_comparison_parts
from evidence_sample import DIRECTORY, read_rows, stable_order
from question_planner import plan_question
from verifier_validation_sample import PRIOR_SAMPLES


def main():
    indexed = {row["doc_id"] for row in read_rows(DIRECTORY / "evidence-release-documents.jsonl")}
    excluded = {row["question_id"] for name in (*PRIOR_SAMPLES, "verifier-validation")
                for row in read_rows(DIRECTORY / f"{name}.jsonl")}
    matched, other, partial = [], [], []
    for row in read_rows(DIRECTORY / "questions.jsonl"):
        expected = set(row.get("expected_doc_ids") or [])
        plan = plan_question(row["question"])
        if row["question_id"] in excluded or not expected.intersection(indexed):
            continue
        if not expected <= indexed:
            if plan and len(plan) > 1:
                partial.append(row)
        elif time_comparison_parts(row["question"]):
            matched.append(row)
        elif row["question_type"] in {"basic", "constrained", "completeness", "conflicting_info"}:
            other.append(row)
    questions = sorted(matched, key=stable_order) + sorted(other, key=stable_order)[:16]
    questions += sorted(partial, key=stable_order)[:4]
    with (DIRECTORY / "completeness-holdout.jsonl").open("w", encoding="utf-8") as file:
        for row in questions:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"selected": len(questions), "time_comparison_cases": len(matched),
                      "partial": min(4, len(partial))}))


if __name__ == "__main__":
    main()
