"""Freeze regression, development, and test question IDs for the official benchmark.

The earlier samples were generated on another machine and were never committed, so
their exact members are unknown here. This script computes a superset instead: every
question that any earlier answer sampler could have selected, whatever the unknown
exclusions were. Only questions outside that superset can enter development or test.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from answer_completeness import time_comparison_parts
from evidence_sample import DIRECTORY, read_rows, stable_order
from question_planner import plan_question
from time_evidence_sample import TIME
from verifier_validation_sample import STRESS_TYPES

MANIFEST = Path("benchmark_split.json")
QUESTIONS_SHA256 = "f9524b9157cd43aae36b99333a124738804306ea6d07f332d49faa6d3d147905"
SALT = "enterprise-search-split-v1:"
DEVELOPMENT_SHARE = 0.4
# Questions that the README discusses by ID. The superset must contain all of them.
DOCUMENTED_IDS = frozenset(f"qst_{number}" for number in (
    "0011 0016 0021 0025 0040 0068 0083 0102 0128 0221 0318 0421 0434 0469"
).split())


def possible_selection(rows, quota, possibly_excluded):
    """Return every ID a sampler could pick from a group ordered by question hash.

    A row can be selected only if fewer than `quota` earlier rows were certainly
    available. Rows that an older sample may have consumed do not count as certain.
    """
    selected = set()
    certain = 0
    for row in sorted(rows, key=stable_order):
        if quota is not None and certain >= quota:
            break
        selected.add(row["question_id"])
        certain += row["question_id"] not in possibly_excluded
    return selected


def possibly_seen(questions, sources):
    """Replay the earlier samplers in order and return the superset of their picks."""
    gold = {row["question_id"]: set(row["expected_doc_ids"] or []) for row in questions}
    plans = {row["question_id"]: plan_question(row["question"]) for row in questions}

    def group(test):
        return [row for row in questions if test(row, gold[row["question_id"]], plans[row["question_id"]])]

    def indexed(references):
        return bool(references) and references <= sources.keys()

    def partial(references):
        return bool(references & sources.keys()) and not references <= sources.keys()

    # The first pilots used 3,000 Confluence documents and every no-answer question.
    seen = {row["question_id"] for row in questions
            if row["question_type"] == "info_not_found"
            or (gold[row["question_id"]]
                and all(sources.get(doc) == "confluence" for doc in gold[row["question_id"]]))}
    multipart = group(lambda _, refs, plan: indexed(refs) and plan and len(plan) > 1)
    single = group(lambda _, refs, plan: indexed(refs) and plan and len(plan) == 1)

    def of_type(*names):
        return [row for row in single if row["question_type"] in names]

    partial_multipart = group(lambda _, refs, plan: partial(refs) and plan and len(plan) > 1)
    stages = [
        [(multipart, 10), (single, 10)],                       # evidence_sample.py
        [(multipart, 8), (single, 8)],                         # verification_sample.py
        [(multipart, 4), (of_type(*STRESS_TYPES), 8),          # verifier_validation_sample.py
         (of_type("semantic"), 8), (of_type("basic"), 12), (partial_multipart, 4),
         (group(lambda row, refs, plan: partial(refs) and plan and len(plan) == 1
                and row["question_type"] in STRESS_TYPES), 4)],
        [(group(lambda row, refs, _: indexed(refs) and time_comparison_parts(row["question"])), None),
         (group(lambda row, refs, _: indexed(refs) and not time_comparison_parts(row["question"])
                and row["question_type"] in STRESS_TYPES | {"basic"}), 16),
         (partial_multipart, 4)],                              # completeness_sample.py
        [(group(lambda row, refs, _: indexed(refs) and TIME.search(row["question"])), None),
         (group(lambda row, refs, _: partial(refs) and TIME.search(row["question"])), 4)],
    ]                                                          # time_evidence_sample.py
    for stage in stages:
        seen |= set().union(*(possible_selection(rows, quota, seen) for rows, quota in stage))
    return seen


def split_order(question_id):
    return hashlib.sha256((SALT + question_id).encode("utf-8")).digest()


def split_untouched(rows):
    """Divide untouched questions within each type so both splits keep the same mix."""
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row["question_id"])
    development, test = [], []
    for ids in by_type.values():
        ids.sort(key=split_order)
        cut = round(len(ids) * DEVELOPMENT_SHARE)
        development += ids[:cut]
        test += ids[cut:]
    return sorted(development), sorted(test)


def load_split(name, questions_path=DIRECTORY / "questions.jsonl", manifest=MANIFEST):
    frozen = json.loads(manifest.read_text(encoding="utf-8"))
    if hashlib.sha256(questions_path.read_bytes()).hexdigest() != frozen["questions_sha256"]:
        raise ValueError("questions.jsonl differs from the file used to freeze the split")
    wanted = set(frozen["splits"][name])
    return [row for row in read_rows(questions_path) if row["question_id"] in wanted]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Compare with the frozen manifest and exit")
    args = parser.parse_args()
    path = DIRECTORY / "questions.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != QUESTIONS_SHA256:
        raise ValueError("questions.jsonl is not the official v1.0.0 release file")
    questions = list(read_rows(path))
    sources = {row["doc_id"]: row["source_type"]
               for row in read_rows(DIRECTORY / "evidence-release-documents.jsonl")}
    seen = possibly_seen(questions, sources)
    if not DOCUMENTED_IDS <= seen:
        raise ValueError("The superset misses a question that the README reports as evaluated")
    development, test = split_untouched([row for row in questions if row["question_id"] not in seen])
    splits = {"regression": sorted(seen), "development": development, "test": test}
    kind = {row["question_id"]: row["question_type"] for row in questions}
    manifest = {
        "benchmark": "EnterpriseRAG-Bench v1.0.0", "questions_sha256": QUESTIONS_SHA256,
        "counts": {name: {"questions": len(ids), **dict(sorted(Counter(map(kind.get, ids)).items()))}
                   for name, ids in splits.items()},
        "splits": splits,
    }
    if args.check:
        if json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
            raise SystemExit("The regenerated split differs from the frozen manifest")
        print("The frozen split is reproducible")
        return
    if MANIFEST.exists():
        raise SystemExit("The split is already frozen. Use --check to verify it.")
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
