# Enterprise Search

Enterprise Search is a retrieval project for question answering over simulated internal company documents. It uses [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench), which models the fictional company Redwood Inference. The current program returns evidence with its source type, document title, document ID, and passage number. Answer generation and citation validation are later stages.

## Run locally

Use Node.js 24 or later and uv with Python 3.13. The first command exports the first 3,000 documents and all official questions as JSON Lines, one JSON object per line. Use `--documents 0` for the full corpus and `--revision` to select a dataset revision.

```powershell
uv run --python 3.13 --with datasets export_bench.py --documents 3000
node search.mjs ingest data/bench-160.sqlite data/documents.jsonl 160 30
node search.mjs ingest data/bench-sections.sqlite data/documents.jsonl 160 30 sections
node search.mjs evaluate data/bench-sections.sqlite data/questions.jsonl
```

Build the companion vector database once for each passage database you want to search semantically. The first run downloads the public embedding model. The commands below use the fixed-window database to hold chunking constant when comparing retrieval methods.

```powershell
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py build data/bench-160.sqlite
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py search data/bench-160.sqlite "What is the escalation process?" --mode hybrid
foreach ($mode in 'lexical', 'semantic', 'hybrid') {
    uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py evaluate data/bench-160.sqlite data/questions.jsonl --mode $mode
}
```

## How retrieval works

- **Fixed windows** split each document at fixed word counts. An overlap preserves some surrounding text when a fact crosses a boundary.
- **Heading and paragraph boundaries** start a new section at each Markdown ATX heading and pack complete paragraphs within it up to the word limit. The current heading is repeated within that limit. Oversized paragraphs use fixed windows, and overlap is used only when there is room within a section. Plain text still uses blank lines as paragraph boundaries.
- **Lexical search** uses SQLite FTS5 with BM25. The title field has double the weight of the passage field. A word shared with fewer passages carries more weight.
- **Semantic search** embeds the title and passage using [BGE Small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) through FastEmbed. The locally runnable English model produces 384-dimensional vectors. The SQLite companion database persists a [FAISS Flat index](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes). It checks every vector and uses the inner product of normalized vectors, equivalent to cosine similarity. This gives an exact-search reference point before introducing a faster approximate index. Passage row IDs link the index to the text and source metadata. Rebuild the vector database after rebuilding the passage database.
- **Hybrid search** takes the first 40 passages from each retriever by default and combines them with reciprocal rank fusion. A passage receives `weight / (60 + rank)` from each list where it appears. Set the word-search share with `--lexical-weight`. The semantic share is one minus that value. Rank fusion avoids comparing raw BM25 and cosine scores on different scales.
- **Optional reranking** uses [MiniLM-L-6-v2](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2), a small English cross-encoder that scores each question and passage together. Set `--rerank-depth` to choose how many initial candidates are rescored. The program still returns up to ten passages. The default depth is zero, so the baseline does not run the second model.

## How to read the evaluation

The system retrieves up to ten passages, then deduplicates their document IDs in first-appearance order for scoring. Recall is the share of reference documents recovered. Precision is the relevant share of returned unique documents. Mean average precision (MAP) rewards ranking relevant documents near the top and penalizes missed references. These metrics use document-level labels. A hit can contain the relevant document ID even if the picked passage lacks the supporting sentence.

The first 3,000 documents are all from Confluence. Of the 500 questions, 470 have reference IDs, 80 have at least one reference in the sample, and 35 have every reference in the sample. The sample contains 139 of 741 reference occurrences. Questions without reference IDs are included in latency measurements and excluded from retrieval scores. The Python evaluator additionally reports quality on the 35 fully covered questions as a diagnostic alongside the 470-question result. Neither score is a full-corpus leaderboard result.

P95 and P99 describe the times within which 95% and 99% of retrieval requests finish. The Python evaluator warms up once before measuring sequential queries. Semantic and hybrid timings include query embedding and exclude model and database startup. Production latency still needs end-to-end testing with answer generation and concurrent requests.

## Experiment 1. Chunking

| Strategy | Max words / overlap | Passages | Document recall | Document precision | MAP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 80 / 15 | 60,307 | 8.73% | 6.08% | 7.09% |
| Fixed | 160 / 30 | 30,545 | 8.75% | 4.88% | 7.47% |
| Fixed | 320 / 60 | 15,690 | 8.56% | 3.41% | 7.02% |
| Headings and paragraphs | 160 / 30 | 41,617 | 8.94% | 5.75% | 7.36% |

At the same word limit, heading and paragraph chunking raised document recall by 0.19 percentage points and precision by 0.87 points, while MAP fell by 0.10 points. It produced 36% more passages. Keep the 160-word fixed window as the control for the retrieval-mode comparison. The structural strategy remains a candidate for another test on a broader corpus. The fixed-size runs overlapped on one machine, so the earlier latency observations are unsuitable for comparing chunking speed.

Other candidate strategies include packing complete sentences up to a token budget, splitting on shifts in meaning between neighboring sentences, and retrieving small child passages before expanding them to their parent section. A token budget counts the units the model reads, which is useful when long identifiers or tables consume many tokens per word.

## Experiment 2. Retrieval modes

The pilot uses 20 questions selected deterministically from the fully covered questions, their 39 distinct reference documents, and 40 background documents selected by a stable hash of their IDs. All modes use the same 79 documents, 678 fixed-window passages, and 20 questions. This is a controlled comparison of retrieval modes on a deliberately reference-covered corpus. Its scores should not be compared directly with the earlier 3,000-document experiment.

```powershell
uv run --python 3.13 pilot_sample.py
node search.mjs ingest data/pilot-160.sqlite data/pilot-documents.jsonl 160 30
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py build data/pilot-160.sqlite --threads 4
foreach ($mode in 'lexical', 'semantic', 'hybrid') {
    uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py evaluate data/pilot-160.sqlite data/pilot-questions.jsonl --mode $mode --threads 4
}
```

| Mode | Document recall | Document precision | MAP | P95 (ms) | P99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lexical | 94.11% | 35.95% | 77.34% | 3.12 | 3.40 |
| Semantic | 74.50% | 31.75% | 62.83% | 27.88 | 28.44 |
| Hybrid | 85.50% | 36.59% | 66.56% | 29.75 | 33.20 |

Hybrid improved over semantic search by 11.00 percentage points of recall and 3.73 points of MAP. Compared with lexical search, hybrid improved precision by 0.64 points and lost 8.61 points of recall and 10.78 points of MAP. Keep lexical as the quality baseline. The tiny, reference-enriched corpus may favor methods that match identifiers and exact terminology. The comparison does not establish how the retrievers rank on diverse sources or paraphrased questions.

The three evaluation commands ran sequentially with four threads and a warm-up query per mode. With 20 measurements, P99 is the slowest observed request. The pilot only measures local retrieval. Next, inspect separate results for exact identifiers and paraphrases, and test weighted fusion on development questions before checking it on an untouched evaluation set.

## Experiment 3. Question types, fusion weights, and reranking

This experiment reuses the 79 documents, 678 fixed-window passages, and 20 questions from Experiment 2. EnterpriseRAG-Bench labels six pilot questions as `basic` and six as `semantic`. We use `basic` as a proxy for direct wording. It is the dataset's single-document question category, so it does not guarantee exact term overlap. The `semantic` label is for questions phrased with less keyword overlap. The overall scores also include the other eight questions. All runs used one warm-up query and four CPU threads. Lexical retrieval and FAISS were already built. The timers exclude model load.

| Retriever | Overall recall | Overall precision | Overall MAP | Basic recall | Basic MAP | Semantic recall | Semantic MAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical | 94.11% | 35.95% | 77.34% | 100.00% | 80.56% | 100.00% | 69.05% |
| Semantic | 74.50% | 31.75% | 62.83% | 100.00% | 88.89% | 50.00% | 25.56% |
| Hybrid 25/75 | 80.50% | 34.77% | 67.85% | 100.00% | 100.00% | 66.67% | 26.94% |
| Hybrid 50/50 | 85.50% | 36.59% | 66.56% | 100.00% | 100.00% | 83.33% | 21.53% |
| Hybrid 65/35 | 90.50% | 35.45% | 67.95% | 100.00% | 100.00% | 100.00% | 26.16% |
| Hybrid 75/25 | 92.33% | 36.22% | 67.82% | 100.00% | 91.67% | 100.00% | 29.72% |
| Hybrid 90/10 | 93.00% | 36.03% | 73.38% | 100.00% | 91.67% | 100.00% | 48.61% |

Weights are lexical/semantic. A 90/10 split led the hybrid settings in overall recall and MAP. Relative to the 50/50 baseline it added 7.50 percentage points of recall and 6.83 points of MAP. Lexical search still led on both overall measures. In the semantic group, returning the relevant document somewhere in the first ten passages was easier than placing it high. For example, hybrid 90/10 reached the same recall as lexical but its MAP was 20.44 points lower.

To reproduce the weight sweep after building the pilot indexes:

```powershell
foreach ($weight in '0.25', '0.50', '0.65', '0.75', '0.90') {
    uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py evaluate data/pilot-160.sqlite data/pilot-questions.jsonl --mode hybrid --lexical-weight $weight --threads 4
}
```

### Reranking results

The cross-encoder receives the title and passage together with the question. At depth 10 it can only reorder the ten candidates. At depth 20 it can replace passages that would otherwise appear in the final ten. The total P95/P99 columns include initial retrieval and reranking. The reranker-only column times the second scoring and sorting stage.

| First-stage retrieval | Rerank depth | Recall | Precision | MAP | Total P95 (ms) | Total P99 (ms) | Reranker P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lexical | 0 | 94.11% | 35.95% | 77.34% | 3.89 | 4.91 | — |
| Lexical | 10 | 94.11% | 35.95% | 81.69% | 1,497.32 | 1,781.41 | 1,494.90 |
| Lexical | 20 | 88.56% | 38.40% | 77.30% | 4,355.35 | 10,077.61 | 4,349.15 |
| Hybrid 75/25 | 0 | 92.33% | 36.22% | 67.82% | 30.62 | 36.35 | — |
| Hybrid 75/25 | 20 | 88.00% | 38.21% | 77.41% | 3,277.03 | 3,906.38 | 3,202.52 |

Reranking the first ten lexical hits improved overall MAP by 4.35 percentage points with the same retrieved evidence. Basic MAP rose from 80.56% to 100.00%, while semantic MAP fell from 69.05% to 66.67%. The semantic group lost one reference when lexical search reranked 20 candidates and kept ten. With the 75/25 hybrid, reranking 20 raised semantic MAP from 29.72% to 55.56% but lowered semantic recall from 100.00% to 83.33%. The hybrid gained 9.59 points of overall MAP and lost 4.33 points of overall recall.

Keep lexical search with reranking disabled as the default. Depth 10 is a candidate when ranking quality is worth the observed latency. With only 20 requests per setting, P99 is the slowest observed request, and the 10-second value at lexical depth 20 needs a larger timing run before it can characterize typical tail behavior. These experiments use the same pilot for all comparisons, including weight selection. They do not estimate held-out quality or production latency.

```powershell
foreach ($depth in 10, 20) {
    uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py evaluate data/pilot-160.sqlite data/pilot-questions.jsonl --mode lexical --rerank-depth $depth --threads 4
}
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 vector_search.py evaluate data/pilot-160.sqlite data/pilot-questions.jsonl --mode hybrid --lexical-weight 0.75 --rerank-depth 20 --threads 4
```

## Next evaluation cycle

Repeat on mixed sources with broader reference coverage and an untouched evaluation split. Hold the retrieval method fixed when comparing chunkers and hold the chunker fixed when comparing search modes. Compare quality, index size, and latency before changing the default. Verify source IDs against returned evidence and measure whether cited text supports each answer claim. Include unanswerable and conflicting-evidence questions in the factuality evaluation. Measure end-to-end P95/P99 under concurrent traffic after deploying a demo.
