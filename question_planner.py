"""Conservative decomposition for English questions with explicit requirements."""
import re

QUESTION_START = r"(?:what|which|who|when|where|why|how|do|does|did|is|are|can|should)\b"
COORDINATOR = re.compile(rf"(?:,\s*|\s+)and\s+(?={QUESTION_START})", re.IGNORECASE)
SCOPE = re.compile(
    rf"^((?:in|for|during|under|according to|after|before|across)\b[^?]+?),\s+(?={QUESTION_START})",
    re.IGNORECASE,
)
REFERENT = re.compile(r"\b(?:it|its|they|them|their|this|these|those|afterward)\b", re.IGNORECASE)
OPEN_LIST = re.compile(
    r"\b(?:including|respectively|and/or|complete mapping|all of|which (?:two|three|four)|"
    r"(?:required|mandatory) (?:fields|steps|items|events)|"
    r"(?:what|which) (?:fields|steps|items|events|milestones|exceptions)|guidelines)\b",
    re.IGNORECASE,
)
NOUN_PAIR = re.compile(
    r"^(what (?:is|are) )(.+?)\s+and\s+(?:the\s+)?"
    r"((?:time window|duration|target date|target quarter|default window|expiration period)\b[^?]*?)"
    r"\s+((?:used for|for|in|during|under)\b[^?]+)$",
    re.IGNORECASE,
)
THRESHOLD_DURATION = re.compile(r"^how long (?:does|must) it (?:need to be |be )?sustained$", re.IGNORECASE)
THRESHOLD = re.compile(r"^what\s+(.+?threshold)\s+triggers?\s+([^,]+?)(?:\s+based on .+)?$", re.IGNORECASE)
LOCATION = re.compile(r"\b(in the [^?,]+?)\s+(?:during|at)\b", re.IGNORECASE)
MEASURE_RANGE = re.compile(r"^what\s+([\w-]+(?:\s+[\w-]+){0,2})\s+range\b", re.IGNORECASE)
IMPLICIT_LIMIT = re.compile(r"^(what\s+(?:short-term\s+)?(?:maximum|minimum))\s+(?=is\b)",
                            re.IGNORECASE)
NESTED_REQUIREMENT = re.compile(
    r"\b(?:and whether|and target ship date|and target quarters|what details|"
    r"follow-up steps|mitigation \+|and maximum|and max)\b", re.IGNORECASE,
)


def as_question(text):
    return text.strip().rstrip("?") + "?"


def plan_question(question):
    """Return a one-part or multipart plan, or None when coverage is uncertain."""
    text = question.strip()
    if not text:
        return None
    separate = re.split(r"(?<=\?)\s+", text)
    if len(separate) > 1:
        parts = []
        for clause in separate:
            planned = plan_question(clause)
            if not planned:
                return None
            parts.extend(planned)
        return parts

    body = text.rstrip("?").strip()
    scope = ""
    if match := SCOPE.match(body):
        scope = match[1] + ", "
        body = body[match.end():]

    clauses = [clause.strip(" ,") for clause in COORDINATOR.split(body)]
    if len(clauses) > 1:
        if not re.match(QUESTION_START, clauses[0], re.IGNORECASE):
            return None
        continuation_scope = scope
        if not scope and (location := LOCATION.search(clauses[0])):
            continuation_scope = location[1] + ", "
        parts = [as_question(scope + clauses[0])]
        for clause in clauses[1:]:
            if THRESHOLD_DURATION.fullmatch(clause) and (threshold := THRESHOLD.fullmatch(clauses[0])):
                threshold_name, event = threshold.groups()
                clause = f"How long must the {threshold_name} be exceeded to trigger {event}?"
            elif REFERENT.search(clause):
                return None
            elif (measure := MEASURE_RANGE.match(clauses[0])) and (limit := IMPLICIT_LIMIT.match(clause)):
                clause = f"{limit[1]} {measure[1]} level {clause[limit.end():]}"
            parts.append(as_question(continuation_scope + clause))
        if any(OPEN_LIST.search(part) or NESTED_REQUIREMENT.search(part) for part in parts):
            return None
        return parts

    if (OPEN_LIST.search(body) or NESTED_REQUIREMENT.search(body)
            or re.search(r"[,;]\s*(?:and |or )?(?:how|what|which|where|when)\b", body, re.I)):
        return None
    if match := NOUN_PAIR.fullmatch(body):
        form, first, second, shared = match.groups()
        return [as_question(f"{scope}{form}{slot} {shared}") for slot in (first, "the " + second)]
    head = re.split(r"\b(?:according to|for|that|in|before|after|during)\b", body, maxsplit=1,
                    flags=re.IGNORECASE)[0]
    if re.match(r"^(?:what|which) (?:is|are|were|was)\b[^?]+\band\b", head, re.IGNORECASE):
        return None
    return [text]
