**English** · [فارسی](README.fa.md)

# Enterprise Search

[![Tests](https://github.com/blackswift7/Enterprise-Search/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/blackswift7/Enterprise-Search/actions/workflows/tests.yml)

Ask a question about internal company documents and get an answer with the exact supporting text. If the evidence is missing, the system gives no answer. Everything runs locally, without paid services.

![An answer with two cited facts and the supporting passage](demo/screenshot.png)

The data is [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench), 511,958 synthetic documents from a fictional company. For a short overview, read the [simple report](docs/report.md).

## Results

| Stage | Measure | Result |
| --- | --- | ---: |
| Search, 184 held-out test questions | Document recall in the first ten passages | 63.28% |
| Search, 184 held-out test questions | P95 search time, before and after query reduction | 6.91 s to 2.72 s |
| Answers, 43 development questions | Complete and correct | 3 |
| Answers, 43 development questions | Supported but incomplete | 3 |
| Answers, 43 development questions | Unsupported or incorrect | 4 |
| Answers, 43 development questions | No answer given | 33 |

Search is usable, and the answer stage is still weak. The system usually gives no answer rather than guessing, but some of its answers are wrong. The 43 questions were chosen from cases where search had succeeded. Search times are approximate because other work was running on the machine.

## Try the demo

The demo needs [uv](https://docs.astral.sh/uv/) and Node.js 24 or later. One command builds a small index, downloads the two reading models on the first run (about 480 MB), and starts a local page.

```powershell
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 demo_server.py
```

Open http://127.0.0.1:8000. Select a source under an answer to see its passage with the exact quote highlighted. [The twelve demo documents](demo/documents.jsonl) were written for this project and are not part of the benchmark. To use another index, pass its path as the first argument.

There is also a JSON API: `POST /api/ask` takes `{"question": "..."}` and returns the status, answer, citations, and elapsed time.

## How it works

1. **Index.** Documents are split into 160-word passages with 30 words of overlap and stored in SQLite FTS5.
2. **Plan.** Rules split a multipart question into standalone parts.
3. **Search.** Common words are dropped from the query, and BM25 returns ten passages for each part.
4. **Read.** A RoBERTa model selects an exact span from a passage. It does not write new text.
5. **Verify.** A larger RoBERTa model must agree on the span, and the code checks the quote against the stored document.
6. **Answer or abstain.** If any part lacks evidence, the whole answer is withheld.

These steps describe the demo settings. In the command-line tool, the second reader and the extra checks are optional.

## What was tested

| Question | Finding |
| --- | --- |
| Does dropping common words help? | Yes. Search became much faster with slightly better recall, so it is the default. |
| Does reranking help? | It ordered results better in some tests but did not reliably improve recall. |
| Does semantic or hybrid search help? | Neither gave a reliable gain here. |
| Do larger windows help? | They looked best on development questions, but recall fell on other questions. |
| Does a small local LLM answer better? | In a five-question pilot it added one complete answer and one unsupported answer, so it was not adopted. |

Details and commands: [search experiments](docs/retrieval.md) and [answer experiments](docs/answers.md).

## Test the code

```powershell
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 python -m unittest
```

The tests need no model download or benchmark data. GitHub runs them on every push.

## Limits

- The demo accepts connections only from the same computer. It has no login or document access control, so do not use it with real company data.
- The system supports English only and does not resolve conflicts between document versions.
- Speed with several users at once has not been measured.

## License

The code is available under the [MIT License](LICENSE). The benchmark and the models are separate works with their own licenses. The demo includes [Bootstrap](https://getbootstrap.com/), also under the MIT License.
