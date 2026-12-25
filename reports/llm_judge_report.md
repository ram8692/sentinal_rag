# SentinelRAG – LLM-as-a-Judge Report

Generated: 2026-12-25T17:37:40.290428+05:30
Judge model: `llama3.2:latest`
Scale: 1 (poor) to 5 (excellent)

> This report evaluates generated answer quality. It does not replace retrieval metrics.
> The current baseline and Pro collections have different corpus coverage; compare averages cautiously.

## Collection Summary

| Collection | Judged | Accuracy | Completeness | Groundedness | Avg. generation (ms) | Avg. judge (ms) |
|---|---:|---:|---:|---:|---:|---:|
| baseline_docs | 0 / 0 | None | None | None | None | None |
| pro_docs | 1 / 1 | 4 | 5 | 5 | 9102.38 | 5168.9 |

## Per-question Scores

| Collection | Question | Accuracy | Completeness | Groundedness |
|---|---|---:|---:|---:|
| pro_docs | What is object-oriented programming? | 4 | 5 | 5 |

## Score Interpretation

### pro_docs – What is object-oriented programming?
- Accuracy (4): The answer accurately describes OOP as a paradigm that focuses on objects and data, but incorrectly states that it provides security (the reference answer only mentions security as a benefit of OOP).
- Completeness (5): The answer covers all important points in the reference answer, including the definition of OOP, classes, and objects, as well as the benefits of OOP.
- Groundedness (5): The answer is grounded in the retrieved context, as it accurately quotes and references multiple documents (S1-S4) to support its claims about OOP.
- Overall: The answer is mostly accurate, but contains a minor error regarding the provision of security. It is also complete and grounded in the retrieved context.

## Limitations

- Scores are model-judged estimates, not human-verified ground truth.
- The same local model is used for answer generation and judging by default; this can create self-evaluation bias.
- The reference answers and retrieved context quality affect the scores.
- Baseline and Pro currently have unequal source/page coverage. Re-index Pro over the same corpus before claiming a final winner.
- Review a sample of answers manually before using these scores in a resume or public benchmark.
