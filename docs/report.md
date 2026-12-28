**English** · [فارسی](report.fa.md)

# Simple project report

This project is a search and question-answering system for internal company documents. You ask a question, it searches about 512,000 documents, and it shows the answer with the exact supporting text. If it cannot find enough evidence, it gives no answer. The company and its documents are fictional. Everything is free and runs on your own computer.

## How it works

1. **Indexing:** each document is split into 160-word passages and organized like the index at the back of a book.
2. **Retrieval:** unimportant words are removed from the question, and BM25 finds the ten most relevant passages. BM25 gives rarer words a higher score.
3. **Extractive question answering:** the RoBERTa model does not write new text. It selects part of the document.
4. **Verification:** a second model reads the same passage and must agree. The code also checks that the quote is really in the document.
5. **Abstention:** if any part of the question lacks evidence, the system gives no answer.

## What was done

- **Demo:** a simple page for asking questions and seeing the evidence for each answer.
- **Fair evaluation:** questions were divided into three groups, and the test group was run only once.
- **Faster search:** removing unimportant words cut search time by more than half.
- **Other methods tested:** reranking, semantic search, hybrid search, and several others. None gave a reliable enough improvement to become the default.
- **Manual answer review:** answers to 43 questions were compared with the documents and the official answers.
- **Language model trial:** the free Qwen model was tried on five questions and not accepted. It added one complete answer but also one unsupported answer.

## What the numbers mean

- **Recall:** of the correct documents that existed, the share that was found.
- **Precision:** of the things the system returned, the share that was right.
- **P95:** the time within which 95% of searches finish.
- **Facts retrieved:** how many facts needed for the answers appeared in the retrieved passages. This is an automatic estimate.

## Search results

On 184 test questions:

| Measure | Before | Now |
| --- | ---: | ---: |
| Document recall | 62.7% | 63.3% |
| Facts retrieved, of 503 | 258 | 270 |
| Search time (P95, approximate) | 6.9 s | 2.7 s |

Search is much faster, but the recall gain is small.

## Answer results

On 43 development questions where search had succeeded:

| Outcome | Count |
| --- | ---: |
| Correct and complete | 3 |
| Correct but incomplete | 3 |
| Wrong or unsupported | 4 |
| No answer | 33 |

The system answered 10 questions, and 3 answers were complete. **Search is acceptable, but the answer stage is still weak.** The system usually gives no answer instead of guessing, but some of the answers it gives are wrong.

## Choices and trade-offs

| Choice | Benefit | Cost |
| --- | --- | --- |
| Word search instead of semantic search | Fast, free, and explainable | Can miss text with the same meaning but different words |
| Quoting text instead of writing answers | The source of every answer is known | Short and sometimes incomplete answers |
| Strict conditions for answering | Less guessing | Many unanswered questions |

## Limits

- The data is synthetic, and 43 questions is a small sample.
- Those 43 questions were chosen from cases where search succeeded, so the result does not cover all questions.
- The system was built for English questions and documents only.
- The demo runs only on the same computer and has no access control, so it is not ready for real company data.

## Next step

The most important work is improving the answer stage: first find out why 33 questions went unanswered, then change and compare one thing at a time. Full details are in the [search experiments](retrieval.md) and [answer experiments](answers.md).
