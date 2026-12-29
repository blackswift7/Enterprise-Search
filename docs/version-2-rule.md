# Version 2 decision rule

Written before any comparison was run on this corpus. No setting changes after results are seen.

## Questions

1. **Pipeline:** does BM25 + Qdrant semantic search + MiniLM reranking (D) find more reference documents than BM25 alone (A)?
2. **Qdrant:** does Qdrant itself help, or does the gain come only from reranking? This compares D with BM25 + MiniLM reranking (E).

## Fixed data

The 122 development questions and 10,004 passages from milestone 1. Selection fingerprint: `016eb5ee376f43f821784791bb464aea82c15bc0862e82d8d64dc2d11ed7c011`. The test split is not used.

## Methods

| Method | First search | Passages given to MiniLM | Passages returned |
| --- | --- | ---: | ---: |
| A. BM25 | BM25 top 10 | none | 10 |
| B. Semantic | Qdrant top 10 | none | 10 |
| C. Hybrid | BM25 top 40 + Qdrant top 40, fused | none | 10 |
| D. Hybrid + reranking | BM25 top 40 + Qdrant top 40, fused | top 20 | 10 |
| E. BM25 + reranking | BM25 top 20 | top 20 | 10 |

D and E use the same reranker, the same settings and the same number of reranked passages. The only difference is that Qdrant helps to choose the 20 passages in D.

## Fixed settings

| Setting | Value |
| --- | --- |
| Passages | 160 words, 30 words of overlap |
| BM25 | SQLite FTS5, version 1 content words, title weight 2, passage weight 1 |
| Embedding model | `BAAI/bge-small-en-v1.5`, 384 dimensions, title and passage as text, full question as query |
| Qdrant | Version 1.21.0, cosine similarity, HNSW `m=16`, `ef_construct=100`, `hnsw_ef=800` |
| Fusion | Reciprocal rank fusion, constant 60 |
| Fusion weights | 0.5 BM25, 0.5 semantic |
| Candidates for fusion | 40 from BM25, 40 from Qdrant |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2`, title and passage as text, full question, batch size 8 |
| Rerank depth | 20 |
| Returned passages | 10 |
| Ties | Lower passage ID first. In reranking, the earlier order is kept. |
| CPU threads | 2 |

The fusion values are the version 1 defaults. `hnsw_ef=800` was chosen with document titles, not questions: it matched exact search in all 100 title searches.

## What it means to beat another method

D beats another method X if all four conditions hold:

1. Mean document recall of D is at least 2 percentage points higher than X.
2. More questions have better recall with D than worse, with a two-sided sign test below 5%. Questions with equal recall are left out of the test.
3. MAP of D is not lower than X.
4. P95 search time of D is at most 5 seconds on this machine.

The same test and the same limits are used for D against A and for D against E.

## Decision 1: the pipeline (D against A)

| Outcome | Conclusion |
| --- | --- |
| D beats A | The pipeline is promising. Test it on a larger corpus next. |
| Only condition 4 fails | The pipeline ranks better but is too slow here. |
| A is better on more questions, with a sign test below 5% | BM25 is better here. |
| Anything else | No clear gain. Keep BM25. |

## Decision 2: Qdrant itself (D against E)

**We say that Qdrant helps only if D beats both A and E.** Beating A alone is not enough.

| Outcome | Conclusion |
| --- | --- |
| D beats A and E | Qdrant adds a gain that reranking alone does not give. |
| D beats A but not E | The gain cannot be credited to Qdrant. Reranking alone may explain it. |
| D beats E but not A | Qdrant improves reranked BM25, but the pipeline is not better than plain BM25. Keep BM25. |
| D beats neither | No evidence that Qdrant helps here. |

If only condition 4 fails in either comparison, we report the quality gain and say that it is too slow here. If E is better than D on more questions, with a sign test below 5%, we say that adding Qdrant made reranked results worse.

"No evidence" does not prove that Qdrant has no effect. It means that this experiment did not show one.

B and C, and E against A, are reported to explain the results. They decide nothing. No outcome changes the version 1 default.

## Measurement

- Report recall, precision, MAP and P95 time for every method. Report better / worse / same question counts for B, C, D and E against A, and for D against E.
- Labels are used only to score finished rankings. They never reach a query or a model.
- Time covers the whole search, including embedding the question and reranking. It excludes startup. Use one warm-up question and a different method order for each question. Every method runs its own full search, so no method reuses another method's work.
- Run once. Repeat only after a crash or a code error, and report every repeat.

## Limits

- This corpus is much easier than the full one: 10,004 passages instead of 2.8 million, and every reference document is present. Results are comparable only within this experiment.
- 106 of the 122 questions have one reference document. If A or E already finds most of them, few questions can improve. The sign test needs at least six changed questions, all in one direction, to pass.
- Version 1 experiments already used these development questions, so this is not a final, unseen test.
- The 5-second limit was chosen without timing MiniLM on this machine.
