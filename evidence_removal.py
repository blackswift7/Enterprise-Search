"""Rerun a question after hiding one fact, without copying or altering the index."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from answer_search import NO_ANSWER, answer_request, verify_citation


class NoReader:
    """Stop a run that would need a model, so model-free results stay model-free."""

    def candidates(self, question, hits):
        raise RuntimeError("This question left the model-free time-evidence path")


def remove_text(db, removals):
    """Blank exact text in the listed documents and return the number of changed passages."""
    changed = 0
    for removal in removals:
        rows = db.execute("SELECT rowid, passage FROM passages WHERE doc_id = ? AND instr(passage, ?)",
                          (removal["doc_id"], removal["text"])).fetchall()
        if not rows:
            raise ValueError(f'No passage of {removal["doc_id"]} contains {removal["text"]!r}')
        for rowid, passage in rows:
            db.execute("UPDATE passages SET passage = ? WHERE rowid = ?",
                       (passage.replace(removal["text"], " "), rowid))
        changed += len(rows)
    return changed


def answers(db, question, reader):
    return answer_request(db, reader, question, 5.0, completeness=True, time_evidence=True)


def all_cited(db, result):
    if "parts" not in result:
        return verify_citation(db, result)
    return all(verify_citation(db, {"status": "answered", "answer": part["answer"],
                                    "citations": [result["citations"][part["citation"] - 1]]})
               for part in result["parts"])


def run_case(db, case, reader):
    """Compare intact evidence with the same index after the removal, then roll back."""
    intact = answers(db, case["question"], reader)
    intact_ok = (intact["status"] == "answered" and all_cited(db, intact)
                 and all(value in intact["answer"] for value in case["expected_values"]))
    db.execute("BEGIN")
    try:
        changed = remove_text(db, case["remove"])
        removed = answers(db, case["question"], reader)
    finally:
        db.execute("ROLLBACK")
    return {"case_id": case["case_id"], "intact_complete": intact_ok, "intact_answer": intact["answer"],
            "intact_sources": sorted({item["doc_id"] for item in intact["citations"]}),
            "changed_passages": changed, "abstained_after_removal": removed == NO_ANSWER,
            "answer_after_removal": removed["answer"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("cases", type=Path, nargs="?", default=Path("removal_checks.jsonl"))
    args = parser.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    with closing(sqlite3.connect(args.database, isolation_level=None)) as db:
        results = [run_case(db, case, NoReader()) for case in cases]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
