"""Freeze a broader official validation sample before running either reader."""
import json
from collections import Counter

from evidence_sample import DIRECTORY, read_rows, stable_order
from question_planner import plan_question

STRESS_TYPES = {"constrained", "conflicting_info", "completeness"}
PRIOR_SAMPLES = ("planner-official", "pilot-questions", "evidence-holdout", "verification-holdout")


def main():
    indexed = {row["doc_id"] for row in read_rows(DIRECTORY / "evidence-release-documents.jsonl")}
    excluded = {row["question_id"] for name in PRIOR_SAMPLES
                for row in read_rows(DIRECTORY / f"{name}.jsonl")}
    buckets = {name: [] for name in ("multipart", "similar", "semantic", "basic", "partial_mult",
                                      "partial_conflict")}
    for row in read_rows(DIRECTORY / "questions.jsonl"):
        expected = set(row.get("expected_doc_ids") or [])
        plan = plan_question(row["question"])
        if row["question_id"] in excluded or not plan or not expected.intersection(indexed):
            continue
        category = row["question_type"]
        if not expected <= indexed:
            if len(plan) > 1:
                group = "partial_mult"
            elif category in STRESS_TYPES:
                group = "partial_conflict"
            else:
                continue
        elif len(plan) > 1:
            group = "multipart"
        elif category in STRESS_TYPES:
            group = "similar"
        elif category == "semantic":
            group = "semantic"
        elif category == "basic":
            group = "basic"
        else:
            continue
        row.update(validation_group=group, reference_count=len(expected),
                   indexed_reference_count=len(expected & indexed))
        buckets[group].append(row)

    quotas = {"multipart": 4, "similar": 8, "semantic": 8, "basic": 12,
              "partial_mult": 4, "partial_conflict": 4}
    chosen = []
    for group, quota in quotas.items():
        candidates = sorted(buckets[group], key=stable_order)
        if len(candidates) < quota:
            raise ValueError(f"{group} has {len(candidates)} eligible questions; expected {quota}")
        chosen.extend(candidates[:quota])
    path = DIRECTORY / "verifier-validation.jsonl"
    with path.open("w", encoding="utf-8") as file:
        for record in chosen:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"selected": len(chosen),
                      "groups": Counter(row["validation_group"] for row in chosen)}))


if __name__ == "__main__":
    main()
