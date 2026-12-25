"""Extract a cited answer from retrieved evidence, or abstain."""
import argparse
import json
import math
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from vector_search import latency, open_db, retrieve

MODEL = "onnx-community/roberta-base-squad2-ONNX"
REVISION = "6d1aeed"
MIN_MARGIN = 5.0
MAX_INPUT_TOKENS = 512
MAX_QUESTION_TOKENS = 128
MAX_ANSWER_TOKENS = 40
NO_ANSWER = {"status": "insufficient_evidence", "answer": None, "citations": []}


class EvidenceReader:
    def __init__(self, threads):
        folder = Path(snapshot_download(
            MODEL, revision=REVISION, cache_dir="data/model-cache",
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
    citation = {key: hit[key] for key in ("doc_id", "title", "source_type", "ordinal")}
    citation.update(start=start, end=end, quote=quote, passage=passage)
    return {"status": "answered", "answer": quote, "citations": [citation]}


def answer_question(db, reader, question, margin):
    if not question.strip():
        return dict(NO_ANSWER)
    hits = retrieve(db, None, None, question, "lexical")
    for hit, score, start, end in sorted(reader.candidates(question, hits), key=lambda row: -row[1]):
        if score < margin:
            break
        if result := cited_answer(hit, start, end):
            return result
    return dict(NO_ANSWER)


def verify_citation(db, result):
    if result["status"] == "insufficient_evidence":
        return result["answer"] is None and result["citations"] == []
    if result["status"] != "answered" or len(result["citations"]) != 1:
        return False
    source = result["citations"][0]
    row = db.execute(
        """SELECT title, source_type, passage FROM passages WHERE doc_id=? AND ordinal=?""",
        (source["doc_id"], source["ordinal"]),
    ).fetchone()
    if row != (source["title"], source["source_type"], source["passage"]):
        return False
    start, end = source["start"], source["end"]
    return bool(0 <= start < end <= len(row[2])
                and row[2][start:end] == source["quote"] == result["answer"])


def evaluate(db, reader, path, margin):
    with path.open(encoding="utf-8") as file:
        questions = [json.loads(line) for line in file if line.strip()]
    if not questions:
        raise ValueError("No evaluation questions")
    answer_question(db, reader, questions[0]["question"], margin)
    details, times = [], []
    for row in questions:
        start = time.perf_counter()
        result = answer_question(db, reader, row["question"], margin)
        times.append((time.perf_counter() - start) * 1000)
        expected = set(row.get("expected_doc_ids") or [])
        cited = [item["doc_id"] for item in result["citations"]]
        details.append({
            "question_id": row["question_id"], "question_type": row.get("question_type"),
            "status": result["status"], "answer": result["answer"], "citation_verified": verify_citation(db, result),
            "expected_source": bool(expected.intersection(cited)) if expected else None,
            "citations": [{key: value for key, value in item.items() if key != "passage"}
                          for item in result["citations"]],
        })
    return {
        "margin": margin, "questions": len(details), "answerMs": latency(times),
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
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not math.isfinite(args.min_margin) or args.min_margin < 0:
        parser.error("--min-margin must be finite and nonnegative")
    reader = EvidenceReader(args.threads)
    with closing(open_db(args.database)) as db:
        if args.command == "answer":
            result = answer_question(db, reader, args.input, args.min_margin)
            if not verify_citation(db, result):
                result = dict(NO_ANSWER)
        else:
            result = evaluate(db, reader, Path(args.input), args.min_margin)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
