"""SentinelRAG - Retrieval evaluation for Baseline vs Pro.

Run from the PROJECT ROOT:
    python src/evaluation.py

Input:
    data/eval_dataset.jsonl

Outputs:
    data/evaluation_results.json
    reports/evaluation_report.md

What this script measures:
    - Recall@K: how many of the labelled relevant evidence units were retrieved.
    - MRR@K: how early the first relevant evidence unit appears.
    - nDCG@K: how well relevant evidence units are ordered near the top.
    - Retrieval latency: time spent in the VectorRetriever.retrieve() call.

Important:
    This is RETRIEVAL evaluation, not answer-quality evaluation. The
    expected_answer field is kept for the later LLM-as-a-Judge milestone.

    Labels can be provided at three levels of detail:
      1. relevant_chunk_ids (most precise)
      2. relevant_pages (source + page; recommended for this project now)
      3. relevant_sources (coarsest fallback, matching the original PRD)

    If only relevant_sources is supplied, all chunks from that source are
    treated as the same evidence unit. Page-level or chunk-level labels give
    more meaningful ranking metrics.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from retrieval import VectorRetriever


# ---------------------------------------------------------------------------
# 1. PROJECT SETTINGS
# ---------------------------------------------------------------------------

DATASET_PATH = Path("data/eval_dataset.jsonl")
JSON_REPORT_PATH = Path("data/evaluation_results.json")
MARKDOWN_REPORT_PATH = Path("reports/evaluation_report.md")

# Both collections receive exactly the same questions and Top-K setting.
COLLECTIONS = ("baseline_docs", "pro_docs")
TOP_K = 20


# ---------------------------------------------------------------------------
# 2. LOAD AND CHECK THE GOLDEN DATASET
# ---------------------------------------------------------------------------

def load_eval_dataset(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line and validate the required fields.

    Example JSONL row:
      {
        "question": "What is a class in OOP?",
        "expected_answer": "A class is a blueprint used to create objects.",
        "relevant_sources": ["Java.pdf"],
        "relevant_pages": [{"source": "Java.pdf", "page": 3}],
        "category": "OOP"
      }

    JSONL means each line is a separate JSON object. Do not wrap all rows
    inside one large JSON array.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {path}\n"
            "Create data/eval_dataset.jsonl before running evaluation."
        )

    dataset: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            if not isinstance(item, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )

            question = item.get("question")
            expected_answer = item.get("expected_answer")
            relevant_sources = item.get("relevant_sources")
            category = item.get("category")

            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Line {line_number}: question is required.")
            if not isinstance(expected_answer, str) or not expected_answer.strip():
                raise ValueError(
                    f"Line {line_number}: expected_answer is required."
                )
            if (
                not isinstance(relevant_sources, list)
                or not relevant_sources
                or not all(isinstance(x, str) and x.strip() for x in relevant_sources)
            ):
                raise ValueError(
                    f"Line {line_number}: relevant_sources must be a non-empty list of filenames."
                )
            if not isinstance(category, str) or not category.strip():
                raise ValueError(f"Line {line_number}: category is required.")

            # Optional page-level labels are more precise than source-only labels.
            relevant_pages = item.get("relevant_pages", [])
            if not isinstance(relevant_pages, list):
                raise ValueError(
                    f"Line {line_number}: relevant_pages must be a list when provided."
                )
            for page_label in relevant_pages:
                if (
                    not isinstance(page_label, dict)
                    or not isinstance(page_label.get("source"), str)
                    or page_label.get("page") is None
                ):
                    raise ValueError(
                        f"Line {line_number}: each relevant_pages item needs source and page."
                    )

            # Optional exact chunk labels are the most precise evaluation target.
            relevant_chunk_ids = item.get("relevant_chunk_ids", [])
            if not isinstance(relevant_chunk_ids, list) or not all(
                isinstance(x, str) and x.strip() for x in relevant_chunk_ids
            ):
                raise ValueError(
                    f"Line {line_number}: relevant_chunk_ids must be a list of strings."
                )

            if not relevant_pages and not relevant_chunk_ids and not relevant_sources:
                raise ValueError(
                    f"Line {line_number}: at least one relevance label is required."
                )

            dataset.append(item)

    if not dataset:
        raise ValueError(f"No evaluation questions found in {path}.")

    return dataset


# ---------------------------------------------------------------------------
# 3. CHOOSE HOW A QUESTION'S RELEVANCE IS LABELLED
# ---------------------------------------------------------------------------

def get_gold_evidence_keys(item: dict[str, Any]) -> tuple[str, set[str]]:
    """Return label type and the unique expected evidence units for a question.

    Prefer exact chunk IDs, then source+page labels, then source filenames.
    This priority prevents a coarse source label from overriding a more
    accurate page- or chunk-level label.
    """

    chunk_ids = item.get("relevant_chunk_ids") or []
    if chunk_ids:
        return "chunk", {f"chunk:{chunk_id}" for chunk_id in chunk_ids}

    pages = item.get("relevant_pages") or []
    if pages:
        return (
            "page",
            {
                f"page:{page['source']}|{page['page']}"
                for page in pages
            },
        )

    sources = item["relevant_sources"]
    return "source", {f"source:{source}" for source in sources}


def get_result_evidence_key(
    result: dict[str, Any],
    label_type: str,
) -> str | None:
    """Convert a retrieved chunk into the corresponding relevance key."""

    if label_type == "chunk":
        chunk_id = result.get("id")
        return f"chunk:{chunk_id}" if chunk_id else None

    metadata = result.get("metadata") or {}
    source = metadata.get("source")

    if label_type == "page":
        page = metadata.get("page")
        if source is None or page is None:
            return None
        return f"page:{source}|{page}"

    if label_type == "source":
        return f"source:{source}" if source is not None else None

    return None


# ---------------------------------------------------------------------------
# 4. CALCULATE THE RETRIEVAL METRICS
# ---------------------------------------------------------------------------

def calculate_metrics(
    results: list[dict[str, Any]],
    eval_item: dict[str, Any],
    k: int,
) -> dict[str, float]:
    """Calculate Recall@K, MRR@K, and binary nDCG@K for one question.

    A page/source is counted only once. For example, if five chunks from
    Java.pdf page 2 are returned, they represent one labelled page-level
    evidence unit, not five separate relevant answers.
    """

    label_type, gold_keys = get_gold_evidence_keys(eval_item)
    if not gold_keys:
        raise ValueError("Each evaluation question must have at least one gold label.")

    # Only evaluate the first K results.
    top_results = results[:k]

    seen_relevant_keys: set[str] = set()
    first_relevant_rank: int | None = None
    dcg = 0.0

    for rank, result in enumerate(top_results, start=1):
        result_key = get_result_evidence_key(result, label_type)

        # Ignore irrelevant chunks and repeated hits for the same page/source.
        if (
            result_key is not None
            and result_key in gold_keys
            and result_key not in seen_relevant_keys
        ):
            seen_relevant_keys.add(result_key)

            if first_relevant_rank is None:
                first_relevant_rank = rank

            # Binary relevance: a newly discovered relevant evidence unit gets 1.
            # Rank 1 contributes 1/log2(2) = 1.0.
            dcg += 1.0 / math.log2(rank + 1)

    recall_at_k = len(seen_relevant_keys) / len(gold_keys)
    mrr_at_k = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    # Ideal DCG assumes all known relevant evidence units appear first.
    ideal_relevant_count = min(len(gold_keys), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )
    ndcg_at_k = dcg / idcg if idcg else 0.0

    return {
        f"recall@{k}": recall_at_k,
        f"mrr@{k}": mrr_at_k,
        f"ndcg@{k}": ndcg_at_k,
    }


# ---------------------------------------------------------------------------
# 5. CHECK COLLECTION COVERAGE BEFORE COMPARING THEM
# ---------------------------------------------------------------------------

def get_collection_coverage(retriever: VectorRetriever, collection_name: str) -> dict[str, Any]:
    """Return count and distinct source/page pairs for a collection.

    This check matters because the current Pro collection was initially built
    from only the first three pages of Java.pdf, while baseline indexing used
    the full knowledge-base folder. A comparison with unequal corpus coverage
    must be interpreted cautiously.
    """

    collection = retriever.client.get_collection(name=collection_name)
    count = collection.count()

    source_pages: set[tuple[str, str]] = set()
    sources: set[str] = set()

    if count:
        # Read metadata only; the evaluation does not need to load every text.
        stored = collection.get(
            limit=count,
            include=["metadatas"],
        )
        for metadata in stored.get("metadatas") or []:
            metadata = metadata or {}
            source = metadata.get("source")
            page = metadata.get("page")
            if source is not None:
                sources.add(str(source))
                source_pages.add((str(source), str(page) if page is not None else "N/A"))

    return {
        "collection": collection_name,
        "chunk_count": count,
        "source_count": len(sources),
        "source_page_count": len(source_pages),
        "sources": sorted(sources),
    }


# ---------------------------------------------------------------------------
# 6. EVALUATE ONE COLLECTION AGAINST THE SAME QUESTION SET
# ---------------------------------------------------------------------------

def evaluate_collection(
    retriever: VectorRetriever,
    collection_name: str,
    dataset: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    """Run all golden questions against one collection and aggregate metrics."""

    per_question: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    print("\n" + "=" * 72)
    print(f"Evaluating collection: {collection_name}")
    print("=" * 72)

    for question_number, item in enumerate(dataset, start=1):
        question = item["question"]
        print(f"\n[{question_number}/{len(dataset)}] {question}")

        start_time = perf_counter()
        try:
            results = retriever.retrieve(
                query=question,
                collection_name=collection_name,
                top_k=top_k,
            )
            latency_ms = (perf_counter() - start_time) * 1000.0
            latencies_ms.append(latency_ms)

            metrics = calculate_metrics(results, item, top_k)
            row = {
                "question": question,
                "category": item["category"],
                "retrieved_count": len(results),
                "latency_ms": round(latency_ms, 2),
                **metrics,
                "top_results": [
                    {
                        "rank": result.get("rank"),
                        "id": result.get("id"),
                        "source": (result.get("metadata") or {}).get("source"),
                        "page": (result.get("metadata") or {}).get("page"),
                        "distance": result.get("distance"),
                    }
                    for result in results[:5]
                ],
                "error": None,
            }

            print(
                f"Retrieved: {len(results)} | "
                f"Recall@{top_k}: {metrics[f'recall@{top_k}']:.3f} | "
                f"MRR@{top_k}: {metrics[f'mrr@{top_k}']:.3f} | "
                f"nDCG@{top_k}: {metrics[f'ndcg@{top_k}']:.3f} | "
                f"Latency: {latency_ms:.1f} ms"
            )

        except Exception as exc:
            # Preserve the failed question in the report instead of silently
            # skipping it. This makes dataset or collection problems visible.
            latency_ms = (perf_counter() - start_time) * 1000.0
            row = {
                "question": question,
                "category": item["category"],
                "retrieved_count": 0,
                "latency_ms": round(latency_ms, 2),
                f"recall@{top_k}": 0.0,
                f"mrr@{top_k}": 0.0,
                f"ndcg@{top_k}": 0.0,
                "top_results": [],
                "error": str(exc),
            }
            print("ERROR:", exc)

        per_question.append(row)

    successful_rows = [row for row in per_question if row["error"] is None]

    metric_names = [f"recall@{top_k}", f"mrr@{top_k}", f"ndcg@{top_k}"]
    aggregate = {
        metric_name: mean([row[metric_name] for row in successful_rows])
        if successful_rows
        else 0.0
        for metric_name in metric_names
    }

    aggregate["avg_latency_ms"] = mean(latencies_ms) if latencies_ms else 0.0
    aggregate["successful_questions"] = len(successful_rows)
    aggregate["failed_questions"] = len(per_question) - len(successful_rows)

    return {
        "collection": collection_name,
        "top_k": top_k,
        "question_count": len(dataset),
        "aggregate": aggregate,
        "per_question": per_question,
    }


# ---------------------------------------------------------------------------
# 7. CREATE A HUMAN-READABLE COMPARISON REPORT
# ---------------------------------------------------------------------------

def build_markdown_report(
    results: dict[str, Any],
) -> str:
    """Create a Markdown report comparing Baseline and Pro retrieval."""

    baseline = results["collections"]["baseline_docs"]["aggregate"]
    pro = results["collections"]["pro_docs"]["aggregate"]
    k = results["top_k"]

    rows = [
        "# SentinelRAG – Retrieval Evaluation Report",
        "",
        f"- Generated: {results['generated_at']}",
        f"- Questions: {results['question_count']}",
        f"- Retrieval depth: Top {k}",
        "- Evaluation type: retrieval quality (not answer quality)",
        "",
        "## Baseline vs Pro",
        "",
        "| Metric | baseline_docs | pro_docs | Pro - Baseline |",
        "|---|---:|---:|---:|",
    ]

    metric_labels = [
        (f"Recall@{k}", f"recall@{k}"),
        (f"MRR@{k}", f"mrr@{k}"),
        (f"nDCG@{k}", f"ndcg@{k}"),
    ]

    for label, key in metric_labels:
        b_value = baseline[key]
        p_value = pro[key]
        rows.append(
            f"| {label} | {b_value:.4f} | {p_value:.4f} | {p_value - b_value:+.4f} |"
        )

    b_latency = baseline["avg_latency_ms"]
    p_latency = pro["avg_latency_ms"]
    rows.append(
        f"| Average retrieval latency (ms) | {b_latency:.2f} | {p_latency:.2f} | {p_latency - b_latency:+.2f} |"
    )
    rows.extend(
        [
            "",
            "## Collection Coverage",
            "",
            "| Collection | Chunks | Sources | Source/page pairs |",
            "|---|---:|---:|---:|",
        ]
    )

    for name, coverage in results["coverage"].items():
        rows.append(
            f"| {name} | {coverage['chunk_count']} | "
            f"{coverage['source_count']} | {coverage['source_page_count']} |"
        )

    rows.extend(
        [
            "",
            "> **Comparison warning:** Baseline and Pro should contain the same "
            "source documents/pages for a fair chunking-strategy comparison. "
            "The current Pro index was created from only a small PDF page sample. "
            "Treat these scores as an initial pipeline check until Pro is indexed "
            "over the same knowledge-base coverage.",
            "",
            "## Per-question results",
            "",
        ]
    )

    for collection_name, collection_result in results["collections"].items():
        rows.extend(
            [
                f"### {collection_name}",
                "",
                f"| Question | Recall@{k} | MRR@{k} | nDCG@{k} | Latency ms | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for item in collection_result["per_question"]:
            status = "OK" if item["error"] is None else "ERROR"
            rows.append(
                f"| {item['question'].replace('|', '/')} | "
                f"{item[f'recall@{k}']:.3f} | "
                f"{item[f'mrr@{k}']:.3f} | "
                f"{item[f'ndcg@{k}']:.3f} | "
                f"{item['latency_ms']:.1f} | {status} |"
            )
        rows.append("")

    rows.extend(
        [
            "## Metric definitions",
            "",
            f"- **Recall@{k}:** fraction of labelled relevant evidence units found in the first {k} results.",
            f"- **MRR@{k}:** reciprocal rank of the first relevant result, averaged across questions.",
            f"- **nDCG@{k}:** ranking quality that rewards relevant evidence appearing earlier.",
            "- **Latency:** time spent embedding the query and retrieving results. "
            "It excludes model loading, query rewriting, reranking and answer generation.",
            "",
            "## Dataset label quality",
            "",
            "Page-level labels are used where available. Source-only labels are "
            "coarser because every chunk from the same source is treated as one "
            "evidence unit. For stronger results, label relevant pages or exact chunk IDs.",
            "",
        ]
    )

    return "\n".join(rows)


# ---------------------------------------------------------------------------
# 8. RUN THE COMPLETE EVALUATION
# ---------------------------------------------------------------------------

def main() -> None:
    print("Starting SentinelRAG retrieval evaluation...")
    print("Dataset:", DATASET_PATH)
    print("Top-K:", TOP_K)

    dataset = load_eval_dataset(DATASET_PATH)
    print("Evaluation questions loaded:", len(dataset))

    # Create one retriever so the embedding model is loaded only once.
    retriever = VectorRetriever()

    # Inspect collection sizes and coverage before comparing metrics.
    coverage: dict[str, Any] = {}
    for collection_name in COLLECTIONS:
        coverage[collection_name] = get_collection_coverage(
            retriever,
            collection_name,
        )

    print("\nCollection coverage:")
    for name, info in coverage.items():
        print(
            f"  {name}: {info['chunk_count']} chunks, "
            f"{info['source_count']} sources, "
            f"{info['source_page_count']} source/page pairs"
        )

    if (
        coverage["baseline_docs"]["sources"]
        != coverage["pro_docs"]["sources"]
        or coverage["baseline_docs"]["source_page_count"]
        != coverage["pro_docs"]["source_page_count"]
    ):
        print(
            "\nWARNING: Baseline and Pro contain different source coverage. "
            "Interpret the comparison cautiously. Re-index Pro over the same "
            "knowledge-base documents before making a final performance claim."
        )

    collection_results: dict[str, Any] = {}
    for collection_name in COLLECTIONS:
        collection_results[collection_name] = evaluate_collection(
            retriever=retriever,
            collection_name=collection_name,
            dataset=dataset,
            top_k=TOP_K,
        )

    report_data = {
        "project": "SentinelRAG",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_path": str(DATASET_PATH),
        "question_count": len(dataset),
        "top_k": TOP_K,
        "coverage": coverage,
        "collections": collection_results,
    }

    # Save machine-readable results for future charts and comparisons.
    JSON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_REPORT_PATH.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save a Markdown report that can be added to the GitHub repository.
    markdown = build_markdown_report(report_data)
    MARKDOWN_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MARKDOWN_REPORT_PATH.write_text(markdown, encoding="utf-8")

    print("\n" + "=" * 72)
    print("FINAL BASELINE VS PRO COMPARISON")
    print("=" * 72)

    for metric_name, label in [
        (f"recall@{TOP_K}", f"Recall@{TOP_K}"),
        (f"mrr@{TOP_K}", f"MRR@{TOP_K}"),
        (f"ndcg@{TOP_K}", f"nDCG@{TOP_K}"),
        ("avg_latency_ms", "Average latency (ms)"),
    ]:
        baseline_value = collection_results["baseline_docs"]["aggregate"][metric_name]
        pro_value = collection_results["pro_docs"]["aggregate"][metric_name]
        print(
            f"{label:24} "
            f"Baseline: {baseline_value:.4f} | "
            f"Pro: {pro_value:.4f}"
        )

    print("\nJSON results saved:", JSON_REPORT_PATH)
    print("Markdown report saved:", MARKDOWN_REPORT_PATH)
    print("\nMilestone 10 retrieval evaluation completed.")


if __name__ == "__main__":
    main()
