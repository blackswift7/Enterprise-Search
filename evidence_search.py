"""Find diverse lexical evidence and nearby context for one answer part."""
import re
from collections import Counter

from vector_search import fuse, lexical

SEARCH_DEPTH = 48
DIRECT_LIMIT = 12
NEIGHBOR_LIMIT = 4
PER_DOCUMENT = 3
QUERY_WORDS = frozenset("""
a an and are as at be been by can could did do does for from had has have how in is it its
of on or should than that the their there these this those to was were what when where
which who why will with would you your according
""".split())
FIELDS = ("rowid", "doc_id", "source_type", "title", "passage", "ordinal")


def focused_query(question):
    terms = re.findall(r"[^\W_]+", question.lower())
    return " ".join(dict.fromkeys(term for term in terms if term not in QUERY_WORDS))


def expanded_evidence(db, question):
    original = lexical(db, question, SEARCH_DEPTH)
    focus = focused_query(question)
    focused = lexical(db, focus, SEARCH_DEPTH) if focus else []
    ranked = fuse(original, focused, lexical_weight=0.6, limit=2 * SEARCH_DEPTH)
    # SQLite's rowid lookup is indexed. Recheck document and passage number before
    # treating consecutive rowids as neighbors.
    def hit(rowid):
        row = db.execute(
            "SELECT rowid, doc_id, source_type, title, passage, ordinal FROM passages WHERE rowid=?",
            (rowid,),
        ).fetchone()
        return dict(zip(FIELDS, row)) if row else None

    selected = {}
    counts = Counter()
    for rowid in ranked:
        item = hit(rowid)
        if item and counts[item["doc_id"]] < PER_DOCUMENT:
            selected[rowid] = item
            counts[item["doc_id"]] += 1
        if len(selected) == DIRECT_LIMIT:
            break

    neighbors = {}
    visited = set(selected)
    for rowid, anchor in selected.items():
        for step in (1, -1):
            if rowid + step in visited:
                continue
            item = hit(rowid + step)
            if (item and item["doc_id"] == anchor["doc_id"]
                    and item["ordinal"] == anchor["ordinal"] + step):
                neighbors[rowid + step] = item
                visited.add(rowid + step)
            if len(neighbors) == NEIGHBOR_LIMIT:
                return [*selected.values(), *neighbors.values()]
    return [*selected.values(), *neighbors.values()]
