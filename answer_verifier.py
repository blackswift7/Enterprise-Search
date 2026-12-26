"""Check that each proposed excerpt answers the question in the right context."""
import math
import re

from evidence_search import focused_query

VERIFIER_MODEL = "onnx-community/roberta-large-squad2-ONNX"
VERIFIER_REVISION = "a398f00"
PROPOSAL_MARGIN = 1.0
CHECK_LIMIT = 4
CASE_MARKERS = re.compile(
    r'`([^`]+)`|"([^"]+)"|\b(\d{4}-\d{2}-\d{2}|[A-Z]{2,}-\d+)\b'
)
APPROVAL_ACTOR = re.compile(r"\bfor ([\w-]+(?: [\w-]+){0,2}) to approve\b", re.IGNORECASE)
RISK_SCOPE = re.compile(
    r"\b(high|medium|low|critical)[ -]risk(?: [\w-]+){0,4} (role|system|tool|request|service)s?\b",
    re.IGNORECASE,
)
GENERIC = frozenset("""
answer cause changed customer default determine details event issue normally policy
problem process reason recommended required specific system used using
""".split())


def case_context_matches(question, hit):
    """Check explicit references and require descriptive overlap with the cited passage."""
    context = f'{hit["title"]} {hit["passage"]}'
    folded = " ".join(context.casefold().split())
    for groups in CASE_MARKERS.findall(question):
        marker = next(value for value in groups if value)
        literal = " ".join(marker.casefold().split())
        if not re.search(rf"(?<!\w){re.escape(literal)}(?!\w)", folded):
            return False

    question_terms = {term for term in focused_query(question).split()
                      if len(term) >= 4 and term not in GENERIC}
    evidence_terms = set(focused_query(context).split())
    if not question_terms:
        return False

    def covered(term):
        if term in evidence_terms:
            return True
        return len(term) >= 5 and any(len(word) >= 5 and word[:5] == term[:5]
                                      for word in evidence_terms)

    minimum = max(min(2, len(question_terms)), math.ceil(0.4 * len(question_terms)))
    return sum(covered(term) for term in question_terms) >= minimum


def normalized_span(hit, start, end):
    return " ".join(hit["passage"][start:end].casefold().split())


def agreed_span(question, hit, proposal, review):
    """Keep the original span or a longer, explicitly timed answer."""
    if normalized_span(hit, *proposal) == normalized_span(hit, *review):
        return proposal
    if not re.match(r"\s*when\b", question, re.IGNORECASE):
        return None

    passage = hit["passage"]
    longer, shorter = sorted((proposal, review), key=lambda span: span[0])
    start, end = longer
    short_start, short_end = shorter
    if not 0 <= start < short_start < short_end == end <= len(passage):
        return None
    if not re.fullmatch(r"\s*after\s+", passage[start:short_start], re.IGNORECASE):
        return None
    duration = normalized_span(hit, *shorter)
    if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)", duration):
        return longer
    return None


def matching_approval_scope(question, hit, start, end):
    """Keep the approver and risk-qualified target tied to the quoted deadline."""
    actor = APPROVAL_ACTOR.search(question)
    nearby = hit["passage"][max(0, start - 220):end + 60]
    if actor and re.search(rf"\+\s*{re.escape(actor[1])}\s*\+", nearby, re.IGNORECASE):
        return False
    requested_risk = RISK_SCOPE.search(question.lower())
    return not requested_risk or requested_risk.groups() in {
        candidate.groups() for candidate in RISK_SCOPE.finditer(nearby.lower())
    }


def verified_candidates(question, proposals, verifier, margin):
    """Yield excerpts whose context and answer agree with the second reader."""
    shortlist = []
    for hit, score, start, end in proposals:
        if score < min(PROPOSAL_MARGIN, margin):
            break
        if case_context_matches(question, hit) and matching_approval_scope(question, hit, start, end):
            shortlist.append((hit, score, start, end))
        if len(shortlist) == CHECK_LIMIT:
            break
    if not shortlist:
        return
    reviewed = {id(hit): (score, start, end)
                for hit, score, start, end in verifier.candidates(question, [row[0] for row in shortlist])}
    for hit, score, start, end in shortlist:
        review = reviewed.get(id(hit))
        if review and review[0] >= margin:
            span = agreed_span(question, hit, (start, end), review[1:])
            if span is not None:
                yield hit, score, *span
