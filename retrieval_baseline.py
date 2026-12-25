"""Compare lexical passage selection at a fixed budget and explain each miss.

Reference documents and answer facts are used only to score finished rankings.
They never reach the query, the ranking, or the planner.
"""
import argparse
import json
import re
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter

from document_search import boost_by_document, companion_path, ranked_documents
from evidence_search import QUERY_WORDS, focused_query
from question_planner import plan_question
from split_benchmark import load_split
from vector_search import TOP_K, latency, lexical, open_db, quality, summarize

DEPTH = 200
FIELDS = ("doc_id", "ordinal", "passage")
# These rubric lines describe what an answer must avoid or may add. They are not required facts.
NOT_REQUIRED = re.compile(r"\b(?:must not|should not (?:claim|state|mention)|may (?:mention|include|also))\b", re.I)
RUBRIC_WORDS = QUERY_WORDS | frozenset("answer must state mention include also not no new only".split())
SUPPORT_SHARE = 0.6


def required_facts(row):
    return [fact for fact in row.get("answer_facts") or [] if not NOT_REQUIRED.search(fact)]


def terms(text):
    """Return exact number-bearing tokens and shortened content words."""
    tokens = re.findall(r"[^\W_]+", re.sub(r"(?<=\d),(?=\d{3})", "", text.lower()))
    numbers = {token for token in tokens if any(char.isdigit() for char in token)}
    words = {token[:5] for token in tokens
             if token not in numbers and token not in RUBRIC_WORDS and len(token) > 2}
    return numbers, words


def fact_located(fact, passages):
    """Approximate passage support: one passage holds every number and most content words."""
    numbers, words = terms(fact)
    return any(numbers <= found_numbers and len(words & found_words) >= SUPPORT_SHARE * len(words)
               for found_numbers, found_words in passages)


def cap_per_document(hits, cap):
    counts, chosen = Counter(), []
    for hit in hits:
        if counts[hit["doc_id"]] < cap:
            chosen.append(hit)
            counts[hit["doc_id"]] += 1
    return chosen


STRATEGIES = {
    "baseline": ("full", None),
    "content-words": ("focused", None),
    "cap-3": ("full", 3),
    "cap-2": ("full", 2),
    "cap-1": ("full", 1),
    "content-words-cap-3": ("focused", 3),
    "documents": ("documents", None),
}
DEFAULT_STRATEGIES = [name for name in STRATEGIES if name != "documents"]


def ranked(db, query):
    return [dict(zip(FIELDS, db.execute("SELECT doc_id, ordinal, passage FROM passages WHERE rowid=?",
                                        (rowid,)).fetchone())) for rowid in lexical(db, query, DEPTH)]


def search_pool(db, companion, form, question):
    if form == "full":
        return ranked(db, question)
    query = focused_query(question)
    hits = ranked(db, query)
    return boost_by_document(hits, ranked_documents(companion, query)) if form == "documents" else hits


def diagnose(row, expected, hits, pool, gold_passages):
    """Name the first retrieval stage that loses required evidence."""
    if not expected <= {hit["doc_id"] for hit in pool}:
        return "document_beyond_depth"
    if not expected <= {hit["doc_id"] for hit in hits}:
        return "document_below_cutoff"
    found = [terms(hit["passage"]) for hit in hits if hit["doc_id"] in expected]
    locatable = [fact for fact in required_facts(row) if fact_located(fact, gold_passages)]
    if not locatable:
        return "support_unknown"
    if not all(fact_located(fact, found) for fact in locatable):
        return "passage_missed"
    return "evidence_retrieved"


def evaluate(db, rows, names, companion=None):
    collected = {name: dict(scores=[], hit=0, full=0, facts=0, ready=0, stages=Counter(), by_type={}) for name in names}
    query_times = {"full": [], "focused": [], "documents": []}
    locatable_total = fact_total = scored = unplanned = 0
    details = []
    for row in rows:
        expected = set(row["expected_doc_ids"] or [])
        if not expected:
            continue
        scored += 1
        pools = {}
        # Alternate the order so neither query form always benefits from cached pages.
        for form in sorted({STRATEGIES[name][0] for name in names}, reverse=bool(scored % 2)):
            start = perf_counter()
            pools[form] = search_pool(db, companion, form, row["question"])
            query_times[form].append((perf_counter() - start) * 1000)
        marks = ",".join("?" * len(expected))
        gold = [terms(text) for text, in db.execute(
            f"""SELECT passage FROM passages WHERE rowid IN
                (SELECT passage_row FROM gold_rows WHERE doc_id IN ({marks}))""", tuple(expected))]
        facts = required_facts(row)
        planned = plan_question(row["question"]) is not None
        unplanned += not planned
        locatable = [fact for fact in facts if fact_located(fact, gold)]
        fact_total += len(facts)
        locatable_total += len(locatable)
        detail = {"question_id": row["question_id"], "question_type": row["question_type"],
                  "planned": planned}
        for name in names:
            form, cap = STRATEGIES[name]
            pool = pools[form]
            hits = (cap_per_document(pool, cap) if cap else pool)[:TOP_K]
            result = collected[name]
            score = quality(hits, expected)
            result["scores"].append(score)
            result["by_type"].setdefault(row["question_type"], []).append(score[0])
            result["hit"] += score[0] > 0
            result["full"] += score[0] == 1
            found = [terms(hit["passage"]) for hit in hits if hit["doc_id"] in expected]
            supported = sum(fact_located(fact, found) for fact in locatable)
            result["facts"] += supported
            stage = diagnose(row, expected, hits, pool, gold)
            result["stages"][stage] += 1
            result["ready"] += planned and stage == "evidence_retrieved"
            detail[name] = {"recall": score[0], "facts": f"{supported}/{len(locatable)}", "stage": stage}
        details.append(detail)
    reference = [score[0] for score in collected[names[0]]["scores"]]
    return {
        "questions": len(rows), "scored": scored, "planner_abstains": unplanned, "required_facts": fact_total,
        "facts_locatable_in_references": locatable_total,
        "queryMs": {form: latency(times) for form, times in query_times.items() if times},
        "strategies": {name: {
            **summarize(result["scores"]), "any_reference": result["hit"], "all_references": result["full"],
            "locatable_facts_retrieved": result["facts"], "evidence_status": dict(result["stages"]),
            "planned_with_evidence": result["ready"],
            f"recall_vs_{names[0]}": {
                "better": sum(new[0] > old for new, old in zip(result["scores"], reference, strict=True)),
                "worse": sum(new[0] < old for new, old in zip(result["scores"], reference, strict=True))},
            "recall_by_type": {kind: [round(sum(values) / len(values), 4), len(values)]
                               for kind, values in sorted(result["by_type"].items())},
        } for name, result in collected.items()},
        "details": details,
    }


def index_references(db, rows):
    """Map reference documents to row IDs once, because doc_id is not an indexed column."""
    wanted = {doc for row in rows for doc in row["expected_doc_ids"] or []}
    db.execute("CREATE TEMP TABLE gold_rows (doc_id TEXT, passage_row INTEGER)")
    db.executemany("INSERT INTO gold_rows VALUES (?, ?)",
                   ((doc, rowid) for rowid, doc in db.execute("SELECT rowid, doc_id FROM passages")
                    if doc in wanted))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("database", type=Path)
    parser.add_argument("--split", choices=("regression", "development", "test"), default="development")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=DEFAULT_STRATEGIES,
                        help="documents also needs the index built by document_search.py")
    parser.add_argument("--details", type=Path, help="Write per-question results. Not allowed for test.")
    args = parser.parse_args()
    if args.split == "test" and args.details:
        parser.error("Per-question test results stay hidden so the split remains usable")
    rows = load_split(args.split)
    with closing(open_db(args.database)) as db:
        index_references(db, rows)
        if "documents" in args.strategies:
            with closing(open_db(companion_path(args.database))) as companion:
                result = evaluate(db, rows, args.strategies, companion)
        else:
            result = evaluate(db, rows, args.strategies)
    details = result.pop("details")
    if args.details:
        args.details.write_text(json.dumps(details, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"split": args.split, "database": args.database.name, **result}, indent=2))


if __name__ == "__main__":
    main()
