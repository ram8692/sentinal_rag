# SentinelRAG – Retrieval Evaluation Report

- Generated: 2026-12-25T17:28:02+05:30
- Questions: 10
- Retrieval depth: Top 20
- Evaluation type: retrieval quality (not answer quality)

## Baseline vs Pro

| Metric | baseline_docs | pro_docs | Pro - Baseline |
|---|---:|---:|---:|
| Recall@20 | 1.0000 | 1.0000 | +0.0000 |
| MRR@20 | 0.8500 | 0.9500 | +0.1000 |
| nDCG@20 | 0.8893 | 0.9631 | +0.0738 |
| Average retrieval latency (ms) | 24.74 | 25.86 | +1.12 |

## Collection Coverage

| Collection | Chunks | Sources | Source/page pairs |
|---|---:|---:|---:|
| baseline_docs | 857 | 3 | 331 |
| pro_docs | 23 | 1 | 3 |

> **Comparison warning:** Baseline and Pro should contain the same source documents/pages for a fair chunking-strategy comparison. The current Pro index was created from only a small PDF page sample. Treat these scores as an initial pipeline check until Pro is indexed over the same knowledge-base coverage.

## Per-question results

### baseline_docs

| Question | Recall@20 | MRR@20 | nDCG@20 | Latency ms | Status |
|---|---:|---:|---:|---:|---|
| What is object-oriented programming? | 1.000 | 1.000 | 1.000 | 39.3 | OK |
| Which languages are described as using classes and objects? | 1.000 | 1.000 | 1.000 | 29.1 | OK |
| What is a class in object-oriented programming? | 1.000 | 1.000 | 1.000 | 23.6 | OK |
| What are the main aspects of object-oriented programming? | 1.000 | 1.000 | 1.000 | 25.8 | OK |
| Which six OOP concepts are listed in the Java notes? | 1.000 | 0.500 | 0.631 | 22.3 | OK |
| What are some key features or advantages of OOP mentioned in the notes? | 1.000 | 1.000 | 1.000 | 22.3 | OK |
| What does a class usually represent in a program? | 1.000 | 0.500 | 0.631 | 22.0 | OK |
| How does a class encapsulate behavior? | 1.000 | 0.500 | 0.631 | 20.9 | OK |
| How does a class encapsulate its state according to the notes? | 1.000 | 1.000 | 1.000 | 20.3 | OK |
| What information is shown in the Student class example? | 1.000 | 1.000 | 1.000 | 21.7 | OK |

### pro_docs

| Question | Recall@20 | MRR@20 | nDCG@20 | Latency ms | Status |
|---|---:|---:|---:|---:|---|
| What is object-oriented programming? | 1.000 | 1.000 | 1.000 | 23.9 | OK |
| Which languages are described as using classes and objects? | 1.000 | 1.000 | 1.000 | 22.5 | OK |
| What is a class in object-oriented programming? | 1.000 | 1.000 | 1.000 | 19.5 | OK |
| What are the main aspects of object-oriented programming? | 1.000 | 1.000 | 1.000 | 23.9 | OK |
| Which six OOP concepts are listed in the Java notes? | 1.000 | 0.500 | 0.631 | 21.5 | OK |
| What are some key features or advantages of OOP mentioned in the notes? | 1.000 | 1.000 | 1.000 | 22.1 | OK |
| What does a class usually represent in a program? | 1.000 | 1.000 | 1.000 | 20.8 | OK |
| How does a class encapsulate behavior? | 1.000 | 1.000 | 1.000 | 21.5 | OK |
| How does a class encapsulate its state according to the notes? | 1.000 | 1.000 | 1.000 | 44.5 | OK |
| What information is shown in the Student class example? | 1.000 | 1.000 | 1.000 | 38.4 | OK |

## Metric definitions

- **Recall@20:** fraction of labelled relevant evidence units found in the first 20 results.
- **MRR@20:** reciprocal rank of the first relevant result, averaged across questions.
- **nDCG@20:** ranking quality that rewards relevant evidence appearing earlier.
- **Latency:** time spent embedding the query and retrieving results. It excludes model loading, query rewriting, reranking and answer generation.

## Dataset label quality

Page-level labels are used where available. Source-only labels are coarser because every chunk from the same source is treated as one evidence unit. For stronger results, label relevant pages or exact chunk IDs.
