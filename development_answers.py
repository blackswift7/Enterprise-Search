"""Run cited answers only on the evidence-retrieved development cohort."""
import argparse
import json
from collections import Counter
from contextlib import closing
from pathlib import Path

from answer_search import EvidenceReader, MIN_MARGIN, answer_request
from answer_verifier import VERIFIER_MODEL, VERIFIER_REVISION
from evidence_search import focused_query
from question_planner import plan_question
from retrieval_baseline import fact_located, index_references, required_facts, terms
from split_benchmark import load_split
from vector_search import open_db, retrieve


def evidence_cohort(db, rows):
    index_references(db, rows)
    cohort = []
    skipped = Counter()
    for row in rows:
        expected = set(row["expected_doc_ids"] or [])
        if not expected or not plan_question(row["question"]):
            skipped["no_reference_or_plan"] += 1
            continue
        hits = retrieve(db, None, None, focused_query(row["question"]), "lexical")
        if not expected <= {hit["doc_id"] for hit in hits}:
            skipped["reference_not_retrieved"] += 1
            continue
        marks = ", ".join("?" for _ in expected)
        reference_terms = [terms(text) for text, in db.execute(
            f"""SELECT passage FROM passages WHERE rowid IN
                (SELECT passage_row FROM gold_rows WHERE doc_id IN ({marks}))""", tuple(expected))]
        located = [fact for fact in required_facts(row) if fact_located(fact, reference_terms)]
        found = [terms(hit["passage"]) for hit in hits if hit["doc_id"] in expected]
        if not located or not all(fact_located(fact, found) for fact in located):
            skipped["fact_proxy_not_retrieved"] += 1
            continue
        cohort.append(row)
    return cohort, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    parser.add_argument("--output", type=Path, required=True, help="Local answer-review JSON Lines file")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    rows = load_split("development", args.questions, Path(__file__).with_name("benchmark_split.json"))
    with closing(open_db(args.database)) as db:
        cohort, skipped = evidence_cohort(db, rows)
        print(json.dumps({"development": len(rows), "cohort": len(cohort), "excluded": skipped}), flush=True)
        if not cohort:
            return
        reader = EvidenceReader(args.threads)
        verifier = EvidenceReader(args.threads, VERIFIER_MODEL, VERIFIER_REVISION)
        with args.output.open("x", encoding="utf-8") as file:
            for index, row in enumerate(cohort, start=1):
                result = answer_request(db, reader, row["question"], MIN_MARGIN,
                                        verifier=verifier, completeness=True, time_evidence=True)
                if result["status"] == "insufficient_evidence" and (
                        result["answer"] is not None or result["citations"]):
                    raise ValueError(f'Abstention leaked answer or citations: {row["question_id"]}')
                file.write(json.dumps({"question_id": row["question_id"], "question": row["question"],
                                       "official_answer": row["gold_answer"], "answer_facts": row["answer_facts"],
                                       "result": result}, ensure_ascii=False) + "\n")
                file.flush()
                print(f'{index}/{len(cohort)} {row["question_id"]} {result["status"]}', flush=True)


if __name__ == "__main__":
    main()
