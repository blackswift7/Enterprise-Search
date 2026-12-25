"""Retrieve exact, label-bound evidence for time comparisons."""
import re
from collections import defaultdict

from answer_completeness import RETENTION_WINDOWS, TIER_COMPARISON, time_comparison_parts
from answer_verifier import case_context_matches
from evidence_search import expanded_evidence

QUANTITY = (
    r"\d+(?:\.\d+)?[\s-]*(?:(?:business|calendar|working)\s+)?"
    r"(?:milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|hours?|days?|weeks?|months?|years?)\b"
)
REGION_COMPARISON = re.compile(
    r"^(.+\b(?:turnaround time|lead time|wait time)\b.+?)\s+in\s+"
    r"([A-Z][\w /-]+?)\s+(?:versus|vs\.?)\s+([A-Z][\w /-]+?)\??$"
)
STATEMENT_BOUNDARY = re.compile(r"\\n|\n|(?<=[.!?;])\s+(?!\d)")


def time_evidence_plan(question):
    text = question.strip()
    if match := TIER_COMPARISON.fullmatch(text):
        parts = time_comparison_parts(text)
        if parts:
            return [(label, part, False) for label, part in zip(match.groups()[1:], parts, strict=True)]
    if RETENTION_WINDOWS.fullmatch(text) and (parts := time_comparison_parts(text)):
        return [(re.search(r"time window for the (.+?) for\b", part, re.I)[1], part, True)
                for part in parts]
    if match := REGION_COMPARISON.fullmatch(text):
        stem, first, second = match.groups()
        return [(label, f"{stem} in {label}?", False) for label in (first, second)]
    return None


def label_pattern(label):
    return r"\b" + r"(?:\s+\w+)?\s+".join(map(re.escape, label.split())) + r"\b"


def statements(passage):
    start = 0
    for boundary in STATEMENT_BOUNDARY.finditer(passage):
        yield start, passage[start:boundary.start()]
        start = boundary.end()
    yield start, passage[start:]


def slot_matches(hit, label, retention):
    name = label_pattern(label)
    passage = hit["passage"]
    if not retention:
        pair = re.compile(
            rf"(?P<value>{QUANTITY})\s*(?:by default\s+)?(?:for|in)\s+(?:the\s+)?{name}"
            rf"|{name}(?:\s+tier)?\s*[:=]\s*(?:within\s+|up to\s+)?(?P<after>{QUANTITY})",
            re.I,
        )
        for match in pair.finditer(passage):
            value = match["value"] or match["after"]
            yield value, match.start(), match.end()
        return
    for offset, line in statements(passage):
        location = re.search(name, line, re.I)
        if not location and label.casefold() == "in-memory cache" and re.search(r"\bcache\b", line, re.I):
            location = re.search(r"\bin-memory\b", line, re.I)
        if not location:
            continue
        duration = re.search(
            rf"\b(?:for|with)\s+(?:up to\s+)?(?P<value>{QUANTITY})",
            line[location.end():], re.I,
        )
        if duration:
            yield duration["value"], offset, offset + len(line)


def find_time_evidence(db, question, plan):
    """Return one exact cited span per label when a single source supports the comparison."""
    sources = defaultdict(dict)
    for query in [question, *(part for _, part, _ in plan)]:
        for hit in expanded_evidence(db, query):
            sources[hit["doc_id"]][hit["ordinal"]] = hit

    complete = []
    for passages in sources.values():
        hits = list(passages.values())
        context = dict(title=hits[0]["title"], passage=" ".join(hit["passage"] for hit in hits))
        if not case_context_matches(question, context):
            continue
        chosen, values = [], []
        for label, part, retention in plan:
            matches = [(value, hit, start, end) for hit in hits
                       for value, start, end in slot_matches(hit, label, retention)]
            keys = {re.sub(r"[^\w.]", "", value.lower()) for value, *_ in matches}
            if len(keys) != 1:
                break
            _, hit, start, end = max(matches, key=lambda match: match[3] - match[2])
            chosen.append((part, hit, start, end))
            values.append(keys.pop())
        if len(chosen) == len(plan):
            complete.append((tuple(values), chosen))
    if not complete or len({values for values, _ in complete}) != 1:
        return None
    return complete[0][1]
