**English** · [فارسی](answers.fa.md)

# Answer experiments

How answers are extracted, checked, and withheld, and what each experiment showed. Experiments 1 to 3 and the data preparation steps are in [search experiments](retrieval.md). Run all commands from the repository root.

## Cited answers and abstention

The answer command uses BM25 with content words only. Function words such as "the" and "which" are dropped from the search and kept for the reader. The answer experiments below were recorded before this became the default, so add `--evidence baseline` to reproduce them. The command reads up to ten passages with a quantized [RoBERTa Base SQuAD2 reader](https://huggingface.co/onnx-community/roberta-base-squad2-ONNX), pinned to revision `6d1aeed`. The reader estimates both the best answer span and a no-answer score for each passage. The difference is an uncalibrated score, not a probability. The threshold is configurable through `--min-margin`.

The reader selects character offsets. The application copies the exact text at those offsets and attaches the document ID, title, source type, passage number, and the original passage. Before returning an answer, it re-reads the passage from SQLite and verifies the quote, offsets, and source metadata. Blank questions, empty retrieval results, invalid citations, and weak evidence return `insufficient_evidence` with a null answer and an empty citation list. The reader does not resolve conflicting source versions.

```powershell
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py answer data/pilot-160.sqlite "How long does contractor access last by default?"
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 python -m unittest -v test_answer_search
```

### Answer evaluation

Rebuild the pilot database as described in Experiment 2. Combine its six `basic` questions with all twenty official `info_not_found` questions. Run the same reader and retrieval pipeline for both groups.

```powershell
Get-Content data/pilot-questions.jsonl | Where-Object { ($_ | ConvertFrom-Json).question_type -eq 'basic' } | Set-Content -Encoding utf8 data/answer-eval.jsonl
Get-Content data/questions.jsonl | Where-Object { ($_ | ConvertFrom-Json).question_type -eq 'info_not_found' } | Add-Content -Encoding utf8 data/answer-eval.jsonl
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/pilot-160.sqlite data/answer-eval.jsonl --evidence baseline
```

The evaluation verifies each citation against stored passage text and reports whether the cited document is listed in the benchmark references. Correctness and completeness also require comparing the actual answer with the benchmark answer and the cited passage. A valid quote from a relevant document can still answer only part of the question.

| Evaluation set | Questions | Answered | Abstained | Correct among answered |
| --- | ---: | ---: | ---: | ---: |
| Official Basic, fully covered by the pilot | 6 | 1 | 5 | 1/1 |
| Official Info Not Found | 20 | 0 | 20 | — |
| Focused single-fact questions drawn from pilot documents | 5 | 1 | 4 | 1/1 |
| Near-match questions with a missing qualifier | 2 | 0 | 2 | — |

Both emitted citations matched the stored text at the cited offsets and used the expected document. Manual comparison with the source confirmed both facts. The official contractor question (`qst_0016`) returned "30 days" from passage 4 of the entitlements playbook. The focused high-variance sample-size question (`focused-04`) returned "500" from passage 5 of the Causal Regression Investigation Handbook, which specifies 500 requests per slice. The focused checks are available in [answer_checks.jsonl](../answer_checks.jsonl). To rerun them, pass that file to the evaluate command in place of the official questions file.

The default margin is 5.0. In the threshold inspection, a margin of 4.0 would have admitted "weekdays" for `qst_0128`, which also asks for the hours. At zero, a heading that omitted both requested latency details would have been accepted for `qst_0025`. We retained 5.0 to favor abstention. The observed answer coverage is low (2 of 11 answerable questions across both sets). The inspection used the same pilot and does not establish a safe threshold for other corpora.

The four automated tests cover exact extraction, citation tampering, altered answers, and abstention on weak, invalid, or empty evidence. The 26-question official pilot had a local P95 of 3.45 seconds and P99 of 3.49 seconds, including retrieval, span selection, and result construction. Citation auditing in the evaluation and model startup are outside those timings. With this small evaluation, the results do not estimate production tail latency or corpus-wide factuality.

## Multipart answers

Give the answer command two to eight standalone question parts by repeating `--part`, or enter multiple standalone questions ending in question marks. Use the `parts` array for benchmark rows. Each part should repeat any entity or qualifier needed to understand it. The system retrieves and scores evidence separately for each part at the same default margin of 5.0. It assembles numbered excerpts only after all required parts pass the stored-source check. Each part includes its own citation reference, and the cited passages may come from different documents.

The command withholds the entire answer if any part is missing, below the margin, or fails verification. It can infer a plan for supported English question structures. The caller can still supply explicit parts for cases the automatic planner cannot resolve. Citations prove the provenance of each excerpt, while correctness still depends on whether each excerpt answers its part.

```powershell
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py answer data/pilot-160.sqlite "Contractor access and regression sample size" --part "What is the company policy for how long contractor access should last by default before it expires, according to the access and permissions playbook?" --part "In the causal regression investigation handbook, how many requests per slice are needed for high-variance tasks?"
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/pilot-160.sqlite multipart_checks.jsonl --single-span-baseline
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/pilot-160.sqlite multipart_checks.jsonl --evidence baseline
```

### Multipart evaluation

The [controlled checks](../multipart_checks.jsonl) combine independently answerable facts from the same 79-document pilot. We compared the original one-span reader on the whole question with the new reader given standalone part questions. Both used the same index, model, and 5.0 margin. The plans and expected answers are in the fixture. The plans are supplied evaluation inputs rather than outputs from an automatic decomposition model. A full success required every requested fact and its correct source.

| Evaluation group | Questions | Complete, correct baseline answers | Complete, correct multipart answers | Multipart abstentions |
| --- | ---: | ---: | ---: | ---: |
| Constructed questions with complete evidence | 3 | 0 | 3 | 0 |
| Constructed questions with one unsupported requirement | 2 | 0 | 0 | 2 |
| Original official multipart probes | 2 | 0 | 0 | 2 |

All seven emitted part citations matched the stored excerpts and were checked against the requested facts. For example, `multi-01` returned "30 days" from the entitlements playbook and "500" from the Causal Regression Investigation Handbook. In an additional ablation, we copied the pilot SQLite index, removed the handbook and all its passages, and ran `multi-01` again. The contractor passage was still available. The response abstained with a null answer and zero citations.

We also repeated the previous 26-question official pilot with explicit plans for `qst_0025` and `qst_0102`. The total remained one correct answer among six answerable questions and 20 abstentions among twenty Info Not Found questions. The two official probes still had required parts below the margin. A lower margin would have admitted a misleading "30 days" answer for a deliberately unsupported contractor qualifier in a separate diagnostic check. Keep the existing margin while improving retrieval and reading for individual parts. The three gains are results on controlled cases, not a benchmark-wide accuracy estimate.

The unit suite also checks that the two-part result has two document citations and that an invalid second citation suppresses the entire response.

## Automatic question planning

[The rule-based planner](../question_planner.py) splits coordinated questions, repeats explicit scope, and handles a few shared requirements. For example, it can connect a duration question to a stated threshold or carry the measured quantity from a range question into a follow-up limit question. It does not generate answer facts, use benchmark labels, or see reference documents. Unresolved references, unsupported open lists, and structurally ambiguous clauses lead to abstention when detected. Some natural-language dependencies are outside its detection rules. Explicit plans remain available for those cases.

The answer pipeline applies the same reader and 5.0 margin to each generated part and checks every citation against SQLite. If any part fails, it emits a null answer and zero citations. In evaluation mode, `automatic_plan` shows what was generated even when the answer was withheld. The answer command still does not display partial answer text.

### Official pilot comparison

The comparison uses the 3,000-document Confluence index from Experiment 1. [The sampler](../planner_sample.py) selects earlier Basic controls, fully covered official questions flagged as complex by the planner, and all 20 official Info Not Found questions. It uses no manual decomposition. The baseline uses the previous explicit-plan-only pipeline on the same questions and without explicit plans.

```powershell
uv run --python 3.13 planner_sample.py
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/bench-160.sqlite data/planner-official.jsonl --manual-plan-only
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/bench-160.sqlite data/planner-official.jsonl --evidence baseline
```

| Official pilot outcome | Explicit-plan-only baseline | Automatic planner |
| --- | ---: | ---: |
| Complete, correct answers among 28 answerable questions | 0 | 1 |
| Abstentions among those 28 questions | 28 | 27 |
| Correct abstentions among 20 Info Not Found questions | 20 | 20 |

The complete answer was `qst_0469`. The two cited facts were the normal daytime cafeteria noise range of 45–55 dB and a short-term lunchtime maximum of 65 dB. Both excerpts came from passage 2 of the reference document. We checked both values and their time qualifiers against the reference answer and the cited passage. The first planner version omitted the word “noise” from the follow-up limit question and abstained. Carrying the measured quantity into the second question recovered the missing answer at the same margin. We used this pilot to make that refinement, so the one-answer gain is a development result and needs independent validation.

For an evidence-ablation check, we copied the index and removed just the lunchtime-limit clause from the reference passage. The daytime range was still indexed. The same official question then returned `insufficient_evidence`, a null answer, and no citations. A separate control composed of two standalone questions returned two citations with intact evidence and also withheld the entire response after removing its second source. All 11 automated tests passed.

## Evidence retrieval per question part

[Expanded evidence retrieval](../evidence_search.py) runs BM25 for the full part question and again for a focused query with common question words removed. It merges the rankings with 60/40 reciprocal rank fusion, takes up to 12 direct passages with at most three direct hits per document, and adds up to four adjacent passages from those documents. Using nearby passages helps when a chunk ends immediately before a supporting statement. The reader still uses the same 5.0 margin and the response still requires verified evidence for every part. The baseline uses the original ten BM25 passages.

### Previously unused official questions

The comparison uses 29,532 documents and 274,643 passages from Confluence, Fireflies, GitHub, and Jira in [EnterpriseRAG-Bench v1.0.0](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/tag/v1.0.0). Both methods searched this same index. The sampler excludes the earlier answer evaluation questions, requires all labeled reference documents to be available, and uses a stable hash of each question ID to select ten multipart and ten single-part questions before running either method.

Place the official `confluence_slice_0001.zip` through `0002`, `fireflies_slice_0001.zip` through `0003`, `github_slice_0001.zip` through `0002`, and `jira_slice_0001.zip` through `0002` in `data/`. First prepare the dataset, pilot sample, and earlier planner sample as described above. Then run:

```powershell
uv run --python 3.13 evidence_sample.py
node search.mjs ingest data/evidence-release.sqlite data/evidence-release-documents.jsonl 160 30
foreach ($mode in 'baseline', 'expanded') {
    uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/evidence-holdout.jsonl --evidence $mode
}
```

| Outcome | Baseline | Expanded |
| --- | ---: | ---: |
| Part queries with at least one labeled question reference in their candidates | 23 / 30 | 24 / 30 |
| Questions with all labeled references among the candidates for their parts | 16 / 20 | 16 / 20 |
| Complete, correct multipart answers | 0 / 10 | 0 / 10 |
| Complete, correct single-part answers | 0 / 10 | 0 / 10 |
| Incorrect emitted answers | 0 | 1 |

Reference coverage is a retrieval diagnostic. The benchmark labels references per question, so the first row does not establish that the specific passage answers the part. We manually compared the only emitted answer with the reference. For `qst_0083`, expanded retrieval found the labeled reference but the reader selected an excerpt from a different invoice-overcharge incident. The quote existed at the cited offsets, yet it did not answer the question. The complete-answer gain was zero. Baseline retrieval remains the default. The expanded mode is available explicitly for comparison.

For a separate incomplete-evidence check, we reused official question `qst_0469` from the earlier experiment. Expanded retrieval answered both parts on the intact four-source index. We copied the database and removed just the short-term lunchtime limit from the reference passage, retaining the daytime range. Expanded retrieval then returned a null answer and zero citations. This demonstrates abstention in that case, while the unrelated-incident error shows that a valid citation and reader margin can still admit an unsupported answer. All 13 automated tests passed.

## Checking answers against the cited case

The optional `--verify-evidence` mode checks each answer part before it can enter the final response. [The verifier](../answer_verifier.py) checks explicit ticket IDs, ISO dates, and quoted terms against the cited title and passage. It also checks overlap with descriptive terms from the question. For supported approval wording it distinguishes an individual approver from a joint approval and checks that the risk qualifier refers to the same kind of target near the excerpt.

The primary reader proposes excerpts with a margin of at least 1.0 at default settings. Up to four case-matching excerpts are read again by a separately trained [RoBERTa Large SQuAD2 model](https://huggingface.co/onnx-community/roberta-large-squad2-ONNX), pinned to `a398f00`. The second reader sees the part question and the same passage. It must pass the normal 5.0 margin and agree on the excerpt. For questions starting with “when,” the two spans may differ only by a leading “after” before the same duration at the same passage offsets. The citation retains “after.” A difference in value, unit, negation, or condition is rejected. If any required part has no accepted excerpt, the system returns a null answer and zero citations. Both readers can still share biases.

### Official verification holdout

[The sampler](../verification_sample.py) selects eight multipart and eight single-part official questions whose labeled reference documents are present in the 29,532-document release index. It excludes questions used by the earlier answer experiments and fixes the selection by question ID hash before inference. Both configurations use the same question plans and baseline BM25 retrieval. The baseline uses the original primary-reader threshold.

```powershell
uv run --python 3.13 verification_sample.py
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/verification-holdout.jsonl
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/verification-holdout.jsonl --verify-evidence
```

| Outcome on 16 official questions | Previous pipeline | Initial verifier | Verifier after approval-scope refinement |
| --- | ---: | ---: | ---: |
| Complete, correct multipart answers | 0 / 8 | 1 / 8 | 1 / 8 |
| Complete, correct single-part answers | 0 / 8 | 0 / 8 | 0 / 8 |
| Incorrect emitted answers | 1 | 1 | 0 |
| Abstentions | 15 | 14 | 15 |

Both verifier versions answered `qst_0318` completely. The job started at `2026-03-09T02:18:22Z` and the rollout was scheduled for `2026-03-17`. We checked both facts against the official answer and verified that the two excerpts come from passages 1 and 6 of the reference Jira ticket. In `qst_0021`, the initial verifier still accepted the wrong deadline from another approval policy. We refined the approval-scope check after inspecting this result, then reran the same 16 questions. The final zero-error count is a development result on that sample. The improvement of one complete answer was already present before that refinement.

The verifier also rejected the previous false answer for `qst_0083` with expanded retrieval enabled. For an evidence-removal control, we built two small, identical nine-document indexes around the candidates for `qst_0318`. The intact index returned both correct dates. In the altered index, we removed the rollout date from the reference document and retained the start timestamp. The response was null and carried zero citations. All 17 automated tests passed. Verification remains opt-in while its coverage and behavior on larger independent samples are evaluated.

### Independent 40-question validation

[The validation sampler](../verifier_validation_sample.py) excludes questions seen by the earlier answer experiments. It locks selection by question ID hash before inference on the same four-source, 29,532-document index. The rules, model revisions, confidence margins and lexical retrieval settings are fixed across this run.

- **32 questions with all distinct references indexed.** Four automatic multipart plans, eight conflict or completeness cases, eight semantic questions, and twelve Basic questions.
- **Eight questions with partial reference coverage.** Four multipart questions and four conflict or completeness questions have at least one labeled document missing from the index. Missing a labeled reference does not by itself prove that the answer is unsupported, so these questions are reported separately and any emitted answer is checked against the reference facts. Controlled removal tests below give a stronger check that a required fact was missing.

```powershell
uv run --python 3.13 verifier_validation_sample.py
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/verifier-validation.jsonl
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/verifier-validation.jsonl --verify-evidence
```

We judge a response as complete only when it contains every fact required by the official answer and its citations support those facts in the correct case. A quote from the correct document can still omit a required condition or an item in a list.

| Outcome | Previous pipeline | Second reader |
| --- | ---: | ---: |
| Complete, correct answers | 0 / 40 | 0 / 40 |
| Supported but incomplete answers | 1 | 1 |
| Unsupported emitted answers | 1 | 0 |
| Abstentions on the eight questions with partial reference coverage | 7 / 8 | 8 / 8 |
| Total abstentions | 38 | 39 |

Both pipelines correctly cited the current 120-second default in the 2025 warm-pool handoff runbook (`qst_0421`). The output omitted the older 180-second default required by the official rubric. For `qst_0434`, the previous pipeline quoted “Fintech” from one company story. One story establishes its own industry but does not support a comparison across all published stories. The second reader withheld the unsupported answer. Neither pipeline met the complete-answer rubric on any of the 40 questions.

We also repeated previously seen challenge cases separately. A three-document index contained the similar invoice and access-policy cases and excluded the designated references for `qst_0083` and `qst_0021`. With expanded retrieval in both arms, the unverified pipeline answered both incorrectly and the verified pipeline abstained on both. In the nine-document `qst_0318` control, the second reader accepted both correct dates on the intact index and withheld the whole answer with zero citations after removing only the rollout date from the reference document. These controls are not part of the 40-question sample. All 17 automated tests passed.

Warm local P50 was 3.07 seconds without verification and 3.18 seconds with it. P95 was 4.66 and 4.48 seconds, respectively. P99 was the single slowest request in each 40-request run at 5.27 and 6.26 seconds. These timings describe this run and do not establish a general latency difference.

Keep the second reader opt-in. The independent sample shows fewer unsupported answers, with zero gain in complete answers. The strict completion failure on `qst_0421` also shows that agreement on an excerpt does not check whether the response covered every required fact.

## Checking answer completeness

The optional `--check-completeness` mode adds narrowly scoped checks for time values. [The completeness rules](../answer_completeness.py) retain a previous duration when the cited passage explicitly links it to a changed current default. For example, an extracted “120 seconds” becomes the exact cited text “120 seconds (was 180s).” When the text signals a changed default and the previous duration is missing, the command withholds the answer.

The same mode also recognizes explicitly named tier wait-time comparisons and retention-window lists. It asks for each named value separately and requires a distinct cited span for each slot. Each quote must contain a duration whose surrounding statement identifies the requested category. Missing or mismatched evidence for one slot withholds the whole answer. These rules do not infer every implicit requirement or verify arbitrary lists and procedures.

### Official completeness evaluation

[The sampler](../completeness_sample.py) excludes questions used by earlier answer experiments and fixes the selection by question ID hash. Both runs use the same release index, BM25 retriever, primary reader, and second reader. The only difference is the completeness flag.

```powershell
uv run --python 3.13 completeness_sample.py
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/completeness-holdout.jsonl --verify-evidence
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/completeness-holdout.jsonl --verify-evidence --check-completeness
```

| Result on 22 previously unused official questions | Without completeness check | With completeness check |
| --- | ---: | ---: |
| Complete, correct answers among 18 fully covered questions | 1 | 1 |
| Complete answers to the two recognized time comparisons | 0 | 0 |
| Abstentions on four questions with some labeled references missing | 4 | 4 |
| Unsupported emitted answers | 0 | 0 |

Both runs correctly answered `qst_0011` with the certification validity of 18 months. Neither answered the hosted-versus-dedicated wait time or the three storage retention windows. The strict completion gain on the 22-question sample was zero.

The previously observed `qst_0421` is a separate regression control. On the same intact one-document index, the original verified path cited “120 seconds,” while completeness checking yielded “120 seconds (was 180s).” Removing the previous duration while retaining the current value and change wording yielded a null answer and zero citations. All 20 automated tests passed. The mode remains opt-in.

## Targeted evidence for time comparisons

The optional `--time-evidence` flag requires `--check-completeness`. For supported tier wait times, storage retention layers, and explicit region comparisons, [the targeted retriever](../time_evidence.py) searches the whole question and each named slot. It binds a duration to its label in the source text and collects the spans from one document after checking case context. The structured path verifies exact offsets in SQLite. It uses direct pattern matches instead of asking the second model to extract those values. Other questions continue through the existing reader pipeline. Missing slots or conflicting complete matches cause abstention. The retention result includes the supporting statement so conditions such as “if pinned” remain visible.

### Official time-evidence evaluation

[The sampler](../time_evidence_sample.py) excludes every earlier answer sample and uses the same four-source release index. Thirteen unused official questions were selected by time-related wording and reference coverage. Nine have all labeled references in the index, including one explicitly supported regional comparison. Four have only part of their labeled references. Both commands keep the same parameters for the ordinary reader path.

```powershell
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 time_evidence_sample.py
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/time-evidence-holdout.jsonl --verify-evidence --check-completeness
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 answer_search.py evaluate data/evidence-release.sqlite data/time-evidence-holdout.jsonl --verify-evidence --check-completeness --time-evidence
```

| Evaluation | Prior pipeline | Targeted time evidence |
| --- | ---: | ---: |
| Complete, correct on 13 unused official questions | 0 | 0 |
| Abstentions on four questions with some references missing | 4 / 4 | 4 / 4 |
| Complete, correct on two previously failed official development cases | 0 / 2 | 2 / 2 |

The new North America versus Europe/Asia-Pacific question (`qst_0221`) still abstained. The source labels the relevant row US and EMEA/APAC. It separately lists different times for laptop procurement, so simple label substitution could select the wrong operation. No regional alias expansion was added.

The two development gains were `qst_0068` (5 ms for Hosted and 10 ms for Dedicated) and `qst_0040` (30 seconds in memory, seven days in the indexed store, and 90 days in cold archive when pinned). The latter includes the archive condition. We checked all five citations against the cited passages and the official answers. These cases informed the matching rules, so their gains are regression results.

In two separate one-document controls, the intact evidence returned complete answers. Removing only the Hosted value or only the 90-day archive value led to a null answer and zero citations, while the other requested values remained indexed. All 24 automated tests passed. Keep the mode opt-in given the zero improvement on the fresh sample.

## Development answer evaluation

The [development answer runner](../development_answers.py) starts with the frozen development split and applies the earlier retrieval diagnostic before running either reader. A question enters the cohort if it has an automatic plan, BM25 content-word search returns all labeled reference documents within ten passages, and those passages contain at least one locatable required fact and all facts the earlier matching heuristic could locate in the reference documents. This is a retrieval proxy, not a judgment that the answer is present. Questions outside the cohort are excluded rather than counted as abstentions.

The answer stage receives only the question and the full index. It uses the demo settings, including the second reader, completeness checks, and targeted time evidence. Review all emitted answers by comparing every claim with its cited passage and the official answer facts. Count a correct, fully supported answer that includes all required facts as complete. Count a supported answer missing required facts as incomplete. Any unsupported or contradicted claim puts the answer in the unsupported category. Abstention requires a null answer and zero citations.

```powershell
uv run --python 3.13 --with fastembed==0.7.4 --with faiss-cpu==1.12.0 development_answers.py data/full-release.sqlite --output data/development-answer-review.jsonl
```

The rebuilt full index matched the documented 511,958 documents and 2,833,906 passages. Of 126 development questions, 43 met the selection criteria. The other 83 were excluded before the answer run: 34 lacked a reference or automatic plan, 32 did not retrieve all reference documents, and 17 did not meet the passage-level fact proxy. The test split was not run.

| Manual outcome | Evidence-retrieved development cohort |
| --- | ---: |
| Complete and correct | 3 / 43 |
| Supported but incomplete | 3 / 43 |
| Unsupported or incorrect | 4 / 43 |
| Abstained with null answer and zero citations | 33 / 43 |

All ten emitted answers were reviewed against the cited passages and the official answer facts. This manual audit uses a selected cohort and does not reproduce the benchmark paper's correctness score.

| Questions | Outcome | Evidence review |
| --- | --- | --- |
| qst_0073, qst_0124, qst_0452 | Complete | Correct credit memo amount, target percentage range, and named asset owner, respectively. |
| qst_0055, qst_0114, qst_0169 | Incomplete | Omitted immutable logging, the general patient-linkability criterion, and the Performance Engineer role, respectively. |
| qst_0149 | Incorrect | Quoted a conflicting April 8 announcement instead of the required April 7 opening. |
| qst_0274 | Unsupported | Quoted the latency target of a similar legaltech customer instead of the requested customer's target range. |
| qst_0423 | Incorrect | Returned the superseded 18-month window instead of the 12-month initial export with its exception. |
| qst_0465 | Unsupported | Quoted the proposed practice day instead of the signup deadline. |

## Local LLM answer pilot

The local development pilot uses Ollama 0.40.26 and
`qwen3:1.7b-q4_K_M` (manifest SHA-256
`8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7`).
The pilot sends the question, its planned parts, and frozen passage texts to
the loopback server. Set `OLLAMA_NO_CLOUD=1` when starting Ollama.
The [pilot runner](../local_llm_pilot.py) uses two CPU threads, temperature zero,
and disables thinking. It writes one checkpoint per question and unloads the
model after each answer. It keeps existing extractive answering available.

Five questions were selected by sorting the SHA-256 hashes of question IDs
in the existing 43-question development cohort. Both methods used the same
frozen retrieval pool for each question. Manual review used the official
required facts with method names hidden.

| Question | Extractive result | Qwen result | Qwen seconds | Qwen peak RAM (GiB) |
|---|---|---|---:|---:|
| qst_0291 | Abstained | Unsupported | 75.52 | 2.13 |
| qst_0067 | Abstained | Abstained | 92.74 | 2.14 |
| qst_0055 | Incomplete | Abstained | 112.92 | 2.13 |
| qst_0060 | Abstained | Abstained | 139.51 | 2.14 |
| qst_0069 | Abstained | Complete | 85.51 | 2.14 |

Qwen added one complete answer and one unsupported answer, so the pilot
missed the acceptance rule of gaining complete answers without increasing
unsupported answers. An exact quote from a debugging discussion passed the
literal citation check but did not answer the deployment approval question.
The three Qwen abstentions failed the quote or required-part validation.
Timings include model loading and exclude retrieval and cooldown intervals.
RAM is the sampled sum of the Ollama process working sets. The 43-question
LLM evaluation and the test split were not run.

These results cannot be compared directly with the [EnterpriseRAG-Bench paper](https://arxiv.org/abs/2605.05253). Its 68.8% is correctness for BM25 plus an LLM on the full benchmark. Development-only scores and manual complete-answer counts have different denominators.

## Demo check

In an earlier 16-question demo check, nine answers were correct and five unsupported questions triggered abstention. The demo also abstained on two answerable questions. In a targeted before-and-after check with both models, "When do vendor support accounts expire?" went from abstaining to citing "after 72 hours". "Who approves hotfixes?" is still open. The 16-question check was not rerun.
