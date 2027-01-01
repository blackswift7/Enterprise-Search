"""Extract a cited answer from retrieved evidence, or abstain."""
import argparse
import json
import math
import re
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from answer_completeness import complete_time_span, comparison_part_supported, time_comparison_parts
from answer_verifier import VERIFIER_MODEL, VERIFIER_REVISION, verified_candidates
from evidence_search import expanded_evidence, focused_query
from question_planner import plan_question
from time_evidence import find_time_evidence, time_evidence_plan
from vector_search import latency, open_db, retrieve

MODEL = "onnx-community/roberta-base-squad2-ONNX"
REVISION = "6d1aeed"
MIN_MARGIN = 5.0
MAX_INPUT_TOKENS = 512
MAX_QUESTION_TOKENS = 128
MAX_ANSWER_TOKENS = 40
DEFAULT_EVIDENCE = "content-words"
NO_ANSWER = {"status": "insufficient_evidence", "answer": None, "citations": []}
MAX_PARTS = 8
DEPENDENT_PART = re.compile(r"(?:\band\b|;)\s+(?:what|which|who|when|where|why|how|whether)\b",
                            re.IGNORECASE)


class EvidenceReader:
    def __init__(self, threads, model=MODEL, revision=REVISION):
        folder = Path(snapshot_download(
            model, revision=revision, cache_dir="data/model-cache",
            allow_patterns=["tokenizer.json", "onnx/model_quantized.onnx"],
        ))
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_INPUT_TOKENS, strategy="only_second")
        self.tokenizer.enable_padding()
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = threads
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder / "onnx/model_quantized.onnx"),
                                            sess_options=settings, providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}

    def candidates(self, question, hits):
        if len(self.tokenizer.encode(question, add_special_tokens=False).ids) > MAX_QUESTION_TOKENS:
            return
        for offset in range(0, len(hits), 4):
            group = hits[offset:offset + 4]
            encoded = self.tokenizer.encode_batch([(question, hit["passage"]) for hit in group])
            inputs = {
                "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
            }
            starts, ends = self.session.run(
                ["start_logits", "end_logits"], {name: inputs[name] for name in self.input_names}
            )
            for hit, item, start_logits, end_logits in zip(group, encoded, starts, ends, strict=True):
                span = best_span(item, start_logits, end_logits)
                if span:
                    yield hit, *span


def best_span(encoding, starts, ends):
    # The first special token is the SQuAD2 model's no-answer alternative.
    null_score = float(starts[0] + ends[0])
    positions = [index for index, sequence in enumerate(encoding.sequence_ids)
                 if sequence == 1 and encoding.offsets[index][1] > encoding.offsets[index][0]]
    best = None
    for i, start in enumerate(positions):
        for end in positions[i:i + MAX_ANSWER_TOKENS]:
            margin = float(starts[start] + ends[end]) - null_score
            if math.isfinite(margin) and (best is None or margin > best[0]):
                best = (margin, encoding.offsets[start][0], encoding.offsets[end][1])
    return best


def cited_answer(hit, start, end):
    passage = hit["passage"]
    if not (hit["doc_id"] and hit["ordinal"] > 0 and 0 <= start < end <= len(passage)):
        return None
    # Copy from the retrieved passage. The model never writes answer text or source IDs.
    quote = passage[start:end].strip()
    if not quote or not any(char.isalnum() for char in quote):
        return None
    start += len(passage[start:end]) - len(passage[start:end].lstrip())
    end = start + len(quote)
    citation = {key: hit[key] for key in ("rowid", "doc_id", "title", "source_type", "ordinal")}
    citation.update(start=start, end=end, quote=quote, passage=passage)
    return {"status": "answered", "answer": quote, "citations": [citation]}


def answer_question(db, reader, question, margin, *, evidence=DEFAULT_EVIDENCE, verifier=None, completeness=False):
    if not question.strip():
        return dict(NO_ANSWER)
    # Content-word search changes only the query. The reader still sees the whole question.
    query = focused_query(question) if evidence == "content-words" else question
    hits = (expanded_evidence(db, question) if evidence == "expanded"
            else retrieve(db, None, None, query, "lexical"))
    proposals = sorted(reader.candidates(question, hits), key=lambda row: -row[1])
    candidates = (verified_candidates(question, proposals, verifier, margin) if verifier is not None
                  else (row for row in proposals if row[1] >= margin))
    for hit, _, start, end in candidates:
        if result := cited_answer(hit, start, end):
            if completeness:
                complete = complete_time_span(question, result["citations"][0])
                if complete is None:
                    return dict(NO_ANSWER)
                return cited_answer(hit, *complete) or dict(NO_ANSWER)
            return result
    return dict(NO_ANSWER)


def verify_citation(db, result):
    if result["status"] == "insufficient_evidence":
        return result["answer"] is None and result["citations"] == []
    if result["status"] != "answered" or len(result["citations"]) != 1:
        return False
    source = result["citations"][0]
    # Only rowid is indexed. The stored document ID and passage number must still match.
    fields = ("doc_id", "ordinal", "title", "source_type", "passage")
    row = db.execute("SELECT doc_id, ordinal, title, source_type, passage FROM passages WHERE rowid=?",
                     (source["rowid"],)).fetchone()
    if row != tuple(source[field] for field in fields):
        return False
    passage = source["passage"]
    start, end = source["start"], source["end"]
    return bool(0 <= start < end <= len(passage)
                and passage[start:end] == source["quote"] == result["answer"])


def multipart_result(parts, citations):
    answer = "\n".join(f'{index}. {part["answer"]} [{part["citation"]}]'
                       for index, part in enumerate(parts, start=1))
    return {"status": "answered", "answer": answer, "parts": parts, "citations": citations}


def answer_request(db, reader, question, margin, parts=None, *, automatic=True, evidence=DEFAULT_EVIDENCE,
                   verifier=None, completeness=False, time_evidence=False):
    """Return all required answers with citations, or withhold the whole response."""
    plan = time_evidence_plan(question) if time_evidence and automatic and parts is None else None
    if plan:
        spans = find_time_evidence(db, question, plan)
        if not spans:
            return dict(NO_ANSWER)
        answers, sources = [], []
        for part, hit, start, end in spans:
            result = cited_answer(hit, start, end)
            if not result or not verify_citation(db, result):
                return dict(NO_ANSWER)
            sources.extend(result["citations"])
            answers.append({"question": part, "answer": result["answer"], "citation": len(sources)})
        return multipart_result(answers, sources)
    comparison = time_comparison_parts(question) if completeness and automatic and parts is None else None
    if comparison:
        parts = comparison
    if parts is None:
        clauses = (plan_question(question) if automatic
                   else re.split(r"(?<=\?)\s+", question.strip()))
        if not clauses or len(clauses) > MAX_PARTS:
            return dict(NO_ANSWER)
        if len(clauses) == 1:
            if not automatic and DEPENDENT_PART.search(question):
                return dict(NO_ANSWER)
            result = answer_question(db, reader, question, margin, evidence=evidence, verifier=verifier,
                                     completeness=completeness)
            return result if verify_citation(db, result) else dict(NO_ANSWER)
        parts = clauses
    if (not isinstance(parts, list) or not 2 <= len(parts) <= MAX_PARTS
            or any(not isinstance(part, str) or not part.strip() for part in parts)):
        raise ValueError(f"Provide between 2 and {MAX_PARTS} nonempty part questions")
    if len({part.strip().casefold().rstrip("?") for part in parts}) != len(parts):
        raise ValueError("Part questions must be distinct")

    answered_parts = []
    citations = []
    seen_spans = set()
    for part in parts:
        result = answer_question(db, reader, part.strip(), margin, evidence=evidence, verifier=verifier,
                                 completeness=completeness)
        if result["status"] != "answered" or not verify_citation(db, result):
            return dict(NO_ANSWER)
        if comparison:
            citation = result["citations"][0]
            key = tuple(citation[field] for field in ("doc_id", "ordinal", "start", "end"))
            if key in seen_spans or not comparison_part_supported(part, result):
                return dict(NO_ANSWER)
            seen_spans.add(key)
        citations.extend(result["citations"])
        answered_parts.append({"question": part.strip(), "answer": result["answer"],
                               "citation": len(citations)})
    return multipart_result(answered_parts, citations)


def evaluate(db, reader, path, margin, *, single_span_baseline=False, manual_plan_only=False,
             evidence=DEFAULT_EVIDENCE, verifier=None, completeness=False, time_evidence=False):
    with path.open(encoding="utf-8") as file:
        questions = [json.loads(line) for line in file if line.strip()]
    if not questions:
        raise ValueError("No evaluation questions")
    def run(row):
        if single_span_baseline:
            result = answer_question(db, reader, row["question"], margin, evidence="baseline")
            return result if verify_citation(db, result) else dict(NO_ANSWER)
        return answer_request(db, reader, row["question"], margin, row.get("parts"),
                              automatic=not manual_plan_only, evidence=evidence, verifier=verifier,
                              completeness=completeness, time_evidence=time_evidence)

    run(questions[0])
    details, times = [], []
    for row in questions:
        start = time.perf_counter()
        result = run(row)
        times.append((time.perf_counter() - start) * 1000)
        expected = set(row.get("expected_doc_ids") or [])
        cited = [item["doc_id"] for item in result["citations"]]
        if "parts" in result:
            verified = all(verify_citation(db, {
                "status": "answered", "answer": part["answer"],
                "citations": [result["citations"][part["citation"] - 1]],
            }) for part in result["parts"])
        else:
            verified = verify_citation(db, result)
        plan = time_evidence_plan(row["question"]) if time_evidence else None
        details.append({
            "question_id": row["question_id"], "question_type": row.get("question_type"),
            "status": result["status"], "answer": result["answer"], "citation_verified": verified,
            "expected_source": bool(expected.intersection(cited)) if expected else None,
            "all_expected_sources": expected.issubset(cited) if expected else None,
            "parts": result.get("parts", []),
            "automatic_plan": ((([part for _, part, _ in plan] if plan else None)
                                or (time_comparison_parts(row["question"]) if completeness else None)
                                or plan_question(row["question"]))
                               if row.get("parts") is None and not single_span_baseline
                               and not manual_plan_only else None),
            "citations": [{key: value for key, value in item.items() if key != "passage"}
                          for item in result["citations"]],
        })
    return {
        "margin": margin, "single_span_baseline": single_span_baseline,
        "manual_plan_only": manual_plan_only,
        "evidence": "baseline" if single_span_baseline else evidence,
        "answer_verifier": VERIFIER_MODEL if verifier is not None else None,
        "completeness_check": completeness,
        "time_evidence": time_evidence,
        "questions": len(details), "answerMs": latency(times),
        "answered": sum(row["status"] == "answered" for row in details),
        "all_citations_verified": all(row["citation_verified"] for row in details),
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("answer", "evaluate"))
    parser.add_argument("database", type=Path)
    parser.add_argument("input", help="Question text or path to benchmark questions")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-margin", type=float, default=MIN_MARGIN)
    parser.add_argument("--part", action="append", help="A required standalone question (repeat for each part)")
    parser.add_argument("--single-span-baseline", action="store_true",
                        help="Evaluate the original one-span pipeline without a part plan")
    parser.add_argument("--manual-plan-only", action="store_true",
                        help="Evaluate the previous pipeline without automatic decomposition")
    parser.add_argument("--evidence", choices=("baseline", "content-words", "expanded"), default=DEFAULT_EVIDENCE,
                        help="Search with every question word, with content words only, or with expanded evidence")
    parser.add_argument("--verify-evidence", action="store_true",
                        help="Check case references and confirm each answer with a second reader")
    parser.add_argument("--check-completeness", action="store_true",
                        help="Require supported time-comparison details before returning an answer")
    parser.add_argument("--time-evidence", action="store_true",
                        help="Find exact per-category statements for recognized time comparisons")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not math.isfinite(args.min_margin) or args.min_margin < 0:
        parser.error("--min-margin must be finite and nonnegative")
    if args.part and args.command != "answer":
        parser.error("--part applies to answer; use the parts field in evaluation rows")
    if (args.single_span_baseline or args.manual_plan_only) and args.command != "evaluate":
        parser.error("Baseline flags apply only to evaluate")
    if args.single_span_baseline and args.manual_plan_only:
        parser.error("Choose one baseline")
    if args.single_span_baseline and (args.verify_evidence or args.check_completeness):
        parser.error("The original one-span baseline does not use optional answer checks")
    if args.time_evidence and not args.check_completeness:
        parser.error("--time-evidence requires --check-completeness")
    reader = EvidenceReader(args.threads)
    verifier = (EvidenceReader(args.threads, VERIFIER_MODEL, VERIFIER_REVISION)
                if args.verify_evidence else None)
    with closing(open_db(args.database)) as db:
        if args.command == "answer":
            result = answer_request(db, reader, args.input, args.min_margin, args.part,
                                    evidence=args.evidence, verifier=verifier,
                                    completeness=args.check_completeness, time_evidence=args.time_evidence)
        else:
            result = evaluate(db, reader, Path(args.input), args.min_margin,
                              single_span_baseline=args.single_span_baseline,
                              manual_plan_only=args.manual_plan_only, evidence=args.evidence,
                              verifier=verifier, completeness=args.check_completeness,
                              time_evidence=args.time_evidence)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
