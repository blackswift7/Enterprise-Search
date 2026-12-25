"""Require supported details for bounded comparisons of time values."""
import re

TIER_COMPARISON = re.compile(
    r"^(.+?),?\s+and how does it differ between ([\w-]+) and ([\w-]+) tiers\??$",
    re.IGNORECASE,
)
RETENTION_WINDOWS = re.compile(
    r"^What are the retention time windows for (.+?) \(([^()]+)\)([^?]*)\??$",
    re.IGNORECASE,
)
DURATION = r"\d+(?:\.\d+)?\s*(?:milliseconds?|ms|seconds?|secs?|s|minutes?|mins?|hours?|days?|weeks?|months?)\b"
PRIOR_VALUE = re.compile(
    rf"\s*(?:\(\s*|[,;]\s*)(?:was|previously|formerly)\s+({DURATION})(?:\s*\))?",
    re.IGNORECASE,
)
CHANGED_DEFAULT = re.compile(
    r"\b(?:now defaults? to|now (?:the )?default(?: is| of| to)?|new default(?: is| of)?)\b",
    re.IGNORECASE,
)
EXPLICIT_HISTORY = re.compile(r"\b(?:previous|earlier|old(?:er)?|former|historical)\b", re.IGNORECASE)
DEFAULT_QUESTION = re.compile(r"\b(?:default|current|now)\b", re.IGNORECASE)


def time_comparison_parts(question):
    """Expand only explicitly enumerated variants with shared time scope."""
    if match := TIER_COMPARISON.fullmatch(question.strip()):
        stem, first, second = match.groups()
        if re.search(r"\b(?:wait time|timeout|latency|duration|retention)\b", stem, re.I):
            return [f"{stem.rstrip(',? ')} for the {label} tier?" for label in (first, second)]
    if match := RETENTION_WINDOWS.fullmatch(question.strip()):
        subject, names, context = match.groups()
        labels = [re.sub(r"^(?:and\s+)?(?:any\s+)?", "", name.strip(), flags=re.I)
                  for name in re.split(r",|\s+and\s+", names) if name.strip()]
        if 2 <= len(labels) <= 4 and all(re.fullmatch(r"[\w -]+", label) for label in labels):
            return [f"What is the retention time window for the {label} for {subject}{context}?"
                    for label in labels]
    return None


def complete_time_span(question, citation):
    """Return a longer exact span, the original span, or None if history is missing."""
    passage, start, end = (citation[key] for key in ("passage", "start", "end"))
    if not DEFAULT_QUESTION.search(question):
        return start, end
    explicit = EXPLICIT_HISTORY.search(question)
    quoted = passage[start:end]
    value = re.match(DURATION, quoted, re.IGNORECASE)
    context = passage[max(0, start - 100):start]
    changed = CHANGED_DEFAULT.search(context)
    if not explicit and not changed:
        return start, end
    if not value:
        return None
    tail_start = start + value.end()
    historical = PRIOR_VALUE.match(passage[tail_start:tail_start + 100])
    if not historical:
        return None
    historical_end = tail_start + historical.end()
    return start, max(end, historical_end)


def comparison_part_supported(question, result):
    """Require a duration and the named variant in the same cited neighborhood."""
    if not re.search(DURATION, result["answer"], re.IGNORECASE):
        return False
    source = result["citations"][0]
    passage, start, end = (source[key] for key in ("passage", "start", "end"))
    separator = r"[;,!?]|(?<!\d)\.|\.(?!\d)|\b(?:and|or|then)\b"
    before = re.split(separator, passage[max(0, start - 85):start], flags=re.I)[-1]
    after = re.split(separator, passage[end:end + 85], maxsplit=1, flags=re.I)[0]
    statement = before + passage[start:end] + after
    label = re.search(r" for the ([\w-]+) tier\?$", question, re.IGNORECASE)
    if not label:
        label = re.search(r"time window for the ([\w -]+?) for\b", question, re.IGNORECASE)
    if not label or len(re.findall(DURATION, statement, re.IGNORECASE)) != 1:
        return False
    phrase = r"\b" + r"(?:\s+\w+)?\s+".join(map(re.escape, label[1].split())) + r"\b"
    return bool(re.search(phrase, statement, re.IGNORECASE))
