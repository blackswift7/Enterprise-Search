**English** · [فارسی](retrieval.fa.md)

# Search experiments

How documents are indexed and searched, and what each search experiment showed. Run all commands from the repository root. For the answer stage, see [answer experiments](answers.md).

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

## Full-corpus evaluation

This evaluation indexes every document in the official v1.0.0 release: 511,958 documents and 2,833,906 passages of 160 words with 30 words of overlap. All 742 reference occurrences are indexed. The passage index takes 5.9 GB.

| Source | Documents | Source | Documents | Source | Documents |
| --- | ---: | --- | ---: | --- | ---: |
| Slack | 285,605 | Google Drive | 25,107 | GitHub | 8,052 |
| Gmail | 121,390 | HubSpot | 15,016 | Jira | 6,118 |
| Linear | 35,308 | Fireflies | 10,173 | Confluence | 5,189 |

[The frozen split](../benchmark_split.json) has 184 regression, 126 development, and 190 test questions. Regression holds every question that an earlier experiment could have selected. `split_benchmark.py --check` confirms the split. It needs `evidence-release-documents.jsonl` from the earlier four-source preparation.

Put `questions.jsonl` and `all_documents.zip` from the official release in `data/`, then run:

```powershell
uv run --python 3.13 release_corpus.py
node search.mjs ingest data/full-release.sqlite data/full-release-documents.jsonl 160 30
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 retrieval_baseline.py data/full-release.sqlite --split development
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 window_search.py data/full-release.sqlite data/full-release-documents.jsonl
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 retrieval_baseline.py data/full-release.sqlite --split development --strategies content-words windows
```

Every method returns ten passages. Recall and MAP use reference documents. "Facts retrieved" counts required facts whose numbers and most content words appear together in one returned reference passage. It is an automatic estimate, not a manual check.

### Test result for content-word search

The rule was fixed before the run. Promote content words if test recall falls by no more than one point, facts retrieved do not fall, and P95 is lower. The test split was run once, and only aggregates were recorded.

| 184 test questions with references | All words | Content words |
| --- | ---: | ---: |
| Document recall | 62.72% | 63.28% |
| MAP | 49.19% | 49.57% |
| Facts retrieved, of 503 locatable | 258 | 270 |
| Questions with better / worse recall | — | 5 / 1 |
| P95 search time | 6.91 s | 2.72 s |

All three conditions held, so content-word search is now the default. The main gain is speed. The recall difference is small. Other work ran on the four-core machine during this test. The two methods alternated on every question, so both were affected, but the absolute times are approximate.

### Development experiments on ranking

Among 122 development questions with references, content-word search left a reference below the first ten passages in 30 cases and outside the first 200 in 21. Many of these questions paraphrase the document. We tested two ways to move the right document up.

| Method on development questions | Recall | MAP | Facts retrieved | Better / worse recall |
| --- | ---: | ---: | ---: | ---: |
| Content words | 62.42% | 48.68% | 189 | — |
| MiniLM reranking, 10 passages | 62.42% | 52.22% | 189 | 0 / 0 |
| MiniLM reranking, 50 passages | 64.14% | 50.58% | 189 | 9 / 10 |
| MiniLM reranking, 100 passages | 63.05% | 49.65% | 172 | 11 / 14 |
| Whole-document fusion, boosting retrieved passages | 64.92% | 52.22% | 188 | 6 / 5 |
| Whole-document fusion, adding two passages per document | 67.27% | 52.85% | 167 | 9 / 3 |

- **Reranking** did not reliably improve recall. Scoring 100 passages took about 11 seconds per question with one thread. The best of eight reranking and fusion settings reached 65.35% recall, with five questions better and four worse.
- **Whole-document fusion** ranks complete documents in a second index and fuses that ranking with the passage ranking. Adding new passages from those documents found more references but displaced passages that held required facts. Boosting only reorders passages that were already retrieved. The code for this version is in commit `a7cb4ea`. The larger windows described below replaced it.
- **Decision.** Neither method is a default. The boosting version changes individual questions almost equally in both directions, adds a 1.3 GB index, and raises P95 from 3.10 to 4.35 seconds.

Word stemming was also tested. It improved ten questions and worsened nine, so it was not added.

### Second round

The rule for this round was fixed first. A method had to improve recall on development questions with a two-sided sign test below 5%, without retrieving fewer required facts.

| Method on 122 development questions | Recall | MAP | Facts retrieved | Better / worse recall |
| --- | ---: | ---: | ---: | ---: |
| Content words (default) | 62.42% | 48.68% | 189 | — |
| Static embeddings only | 34.09% | 24.72% | 98 | 4 / 42 |
| 90% content words, 10% static embeddings | 63.51% | 49.28% | 188 | 2 / 0 |
| 50% content words, 50% static embeddings | 58.53% | 39.67% | 157 | 7 / 13 |
| Add adjacent word pairs as phrases | 60.51% | 46.72% | 176 | 6 / 12 |
| Add eight words from the top five documents | 53.54% | 35.02% | 152 | 3 / 16 |
| Drop words found in over 10% of passages | 58.68% | 43.51% | 178 | 2 / 9 |
| Boost by 640-word windows | 66.52% | 51.71% | 198 | 6 / 1 |

Static embeddings came from [potion-retrieval-32M](https://huggingface.co/minishlab/potion-retrieval-32M). In a short speed test, BGE Small embedded about two passages per second on this machine, which would take about 15 days for the full corpus.

[The window method](../window_search.py) ranks 640-word windows and uses that document order to boost the 160-word passages the reader receives. It was the strongest candidate but missed the 5% rule (p = 0.125). We then ran this one setting on the regression questions, which had not been used to choose it.

| 164 regression questions with references | Content words | With window boost |
| --- | ---: | ---: |
| Document recall | 73.78% | 71.45% |
| MAP | 59.95% | 61.98% |
| Facts retrieved, of 819 locatable | 455 | 474 |
| Questions with better / worse recall | — | 6 / 15 |

The recall gain did not repeat. The boost concentrates the ten passages on fewer documents. That retrieved more required facts in total but lost references. It also raises P95 from about 3.4 to 4.9 seconds, so content-word search remains the default. No method from either round was run on the test split.
