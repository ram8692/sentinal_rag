"""SentinelRAG - Dual-query retrieval and duplicate removal.

Run this script from the PROJECT ROOT:
    python src/dual_retrieval.py

What this file does:
    1. Takes the user's latest question and earlier conversation messages.
    2. Uses QueryRewriter to create a standalone version of the question.
    3. Searches the selected ChromaDB collection with the ORIGINAL question.
    4. Searches the same collection with the REWRITTEN question.
    5. Combines both result lists.
    6. Removes chunks that appeared in both lists.
    7. Combines the two rankings with Reciprocal Rank Fusion (RRF).

Important:
    - This file reuses QueryRewriter from query_rewriter.py.
    - This file reuses VectorRetriever from retrieval.py.
    - It does not create or modify ChromaDB collections.
    - It does not generate the final answer. It only finds and combines context.
    - Both questions search ONE selected collection (pro_docs by default).
      Searching baseline_docs and pro_docs is a separate comparison task.
"""

from __future__ import annotations

import re
from typing import Any

from query_rewriter import QueryRewriter
from retrieval import VectorRetriever


# ---------------------------------------------------------------------------
# 1. PROJECT SETTINGS
# ---------------------------------------------------------------------------

# Retrieve up to 20 chunks for EACH query.
# Two searches can therefore return up to 40 candidates before duplicates
# are removed. The later reranking milestone will select the final best chunks.
RETRIEVAL_K = 20

# Search the semantic (Pro) collection by default.
# Change this to "baseline_docs" when you want to test the baseline collection.
COLLECTION_NAME = "pro_docs"

# RRF is a simple method for combining two ranked result lists.
# The constant 60 is a commonly used smoothing value. It prevents rank 1 or
# rank 2 from receiving an excessively large score.
RRF_CONSTANT = 60


# ---------------------------------------------------------------------------
# 2. SMALL HELPER: NORMALIZE TEXT
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Make text easier to compare by ignoring case and extra whitespace.

    Example:
        "Java   Inheritance" and "java inheritance"
        both become "java inheritance".

    This is only a fallback for records that do not have a stable chunk ID.
    Normally, we identify the same stored chunk by its ChromaDB ID.
    """

    return re.sub(r"\s+", " ", text).strip().casefold()


# ---------------------------------------------------------------------------
# 3. DUAL QUERY RETRIEVER
# ---------------------------------------------------------------------------

class DualQueryRetriever:
    """Search with both the original and rewritten question, then merge results."""

    def __init__(self) -> None:
        # Create the reusable vector search component.
        # It loads the embedding model and connects to ChromaDB once.
        self.vector_retriever = VectorRetriever()

        # Create the component that uses local Llama 3.2 to rewrite questions.
        self.query_rewriter = QueryRewriter()

    @staticmethod
    def _get_result_key(result: dict[str, Any]) -> str:
        """Return an identity key used to detect the same chunk twice.

        First choice: stable ChromaDB chunk ID.
        Fallback: normalized document text if an ID is missing.

        Why use the ID first?
        The original and rewritten searches access the same collection. If
        both searches find the same stored chunk, its ID will be identical.
        """

        chunk_id = result.get("id")

        if isinstance(chunk_id, str) and chunk_id.strip():
            return f"id:{chunk_id.strip()}"

        # Older or custom results might not contain an ID. Use their text as
        # a fallback so the same text is not added twice.
        text = result.get("text", "")
        return f"text:{normalize_text(str(text))}"

    @staticmethod
    def _merge_and_deduplicate(
        original_results: list[dict[str, Any]],
        rewritten_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Merge both ranked lists, remove repeated chunks, and combine ranks.

        We use Reciprocal Rank Fusion (RRF):

            RRF score = 1 / (60 + rank)

        If a chunk appears in BOTH searches, its two scores are added.
        A chunk that ranks well in both lists will usually move higher.

        We combine RANKS rather than comparing distances from two different
        query embeddings. Each query has its own vector, so its distances are
        best interpreted within that query's result list.
        """

        # This dictionary stores one entry per unique chunk.
        # The dictionary key is the stable ID (or fallback text key).
        merged_by_key: dict[str, dict[str, Any]] = {}

        # Process each list separately so we remember which query found a chunk.
        ranked_lists = [
            ("original", original_results),
            ("rewritten", rewritten_results),
        ]

        for query_label, results in ranked_lists:
            # ChromaDB already returns each list in best-first order.
            # enumerate(..., start=1) gives ranks 1, 2, 3, and so on.
            for rank, result in enumerate(results, start=1):
                key = DualQueryRetriever._get_result_key(result)

                # If we have never seen this chunk, create its combined record.
                if key not in merged_by_key:
                    merged_by_key[key] = {
                        **result,
                        "matched_queries": [],
                        "query_ranks": {},
                        "distances_by_query": {},
                        "rrf_score": 0.0,
                    }

                combined_result = merged_by_key[key]

                # Remember whether the original query, rewritten query, or
                # both queries found this chunk.
                if query_label not in combined_result["matched_queries"]:
                    combined_result["matched_queries"].append(query_label)

                # Save this chunk's position in each search result list.
                combined_result["query_ranks"][query_label] = rank

                # Keep distances separate for each query. Do not treat the
                # distance from one query as directly equal to another's.
                combined_result["distances_by_query"][query_label] = result.get(
                    "distance"
                )

                # Add this result's contribution to its combined RRF score.
                combined_result["rrf_score"] += 1.0 / (RRF_CONSTANT + rank)

        # Sort by combined RRF score (highest first).
        # The chunk ID is a final tie-breaker so ordering is stable between runs.
        merged_results = sorted(
            merged_by_key.values(),
            key=lambda item: (
                -item["rrf_score"],
                item.get("id", ""),
            ),
        )

        # Give the merged results their new combined rank: 1, 2, 3, ...
        for new_rank, item in enumerate(merged_results, start=1):
            item["rank"] = new_rank

        return merged_results

    def retrieve(
        self,
        original_question: str,
        conversation_history: list[dict[str, Any]] | None = None,
        collection_name: str = COLLECTION_NAME,
        top_k: int = RETRIEVAL_K,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run query rewriting, two searches, merging, and deduplication.

        Args:
            original_question:
                The exact question the user typed.

            conversation_history:
                Earlier user/assistant messages. Do not include the latest
                question here; it is passed separately as original_question.

            collection_name:
                Which collection to search: "pro_docs" or "baseline_docs".

            top_k:
                How many results to request from EACH query.

            where:
                Optional ChromaDB metadata filter, for example
                {"source": "Java.pdf"}.

        Returns:
            A dictionary containing both queries, both raw result lists,
            the merged unique results, and a small count report.
        """

        # Check the latest question before using either component.
        if not isinstance(original_question, str) or not original_question.strip():
            raise ValueError("Original question must be a non-empty string.")

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        original_question = original_question.strip()

        # STEP 1: Rewrite the follow-up question using the earlier conversation.
        print("\nRewriting the latest question using conversation history...")
        rewritten_question = self.query_rewriter.rewrite_query(
            current_question=original_question,
            conversation_history=conversation_history,
        )

        print("Original query:", original_question)
        print("Rewritten query:", rewritten_question)

        # STEP 2: Search with the exact question typed by the user.
        print("\nSearching with the ORIGINAL query...")
        original_results = self.vector_retriever.retrieve(
            query=original_question,
            collection_name=collection_name,
            top_k=top_k,
            where=where,
        )
        print("Original-query results:", len(original_results))

        # STEP 3: Search with the rewritten standalone question.
        # If rewriting returned the same question, a second identical search
        # would waste time and return the same records, so skip that search.
        same_query = normalize_text(original_question) == normalize_text(
            rewritten_question
        )

        if same_query:
            print("Rewritten query is unchanged; skipping duplicate search.")
            rewritten_results: list[dict[str, Any]] = []
        else:
            print("\nSearching with the REWRITTEN query...")
            rewritten_results = self.vector_retriever.retrieve(
                query=rewritten_question,
                collection_name=collection_name,
                top_k=top_k,
                where=where,
            )

        print("Rewritten-query results:", len(rewritten_results))

        # STEP 4: Merge the two lists and remove repeated chunk IDs.
        merged_results = self._merge_and_deduplicate(
            original_results=original_results,
            rewritten_results=rewritten_results,
        )

        total_before_deduplication = len(original_results) + len(rewritten_results)
        unique_count = len(merged_results)
        duplicates_removed = total_before_deduplication - unique_count

        # Return all the information so later components can use it.
        # The reranker in the next milestone will receive merged_results.
        return {
            "original_question": original_question,
            "rewritten_question": rewritten_question,
            "collection_name": collection_name,
            "original_results": original_results,
            "rewritten_results": rewritten_results,
            "merged_results": merged_results,
            "counts": {
                "original_results": len(original_results),
                "rewritten_results": len(rewritten_results),
                "total_before_deduplication": total_before_deduplication,
                "unique_results": unique_count,
                "duplicates_removed": duplicates_removed,
            },
        }


# ---------------------------------------------------------------------------
# 4. PRINT THE MERGED RESULTS IN A READABLE WAY
# ---------------------------------------------------------------------------

def display_merged_results(
    collection_name: str,
    merged_results: list[dict[str, Any]],
) -> None:
    """Print the unique chunks in their combined RRF ranking order."""

    print("\n" + "=" * 75)
    print("MERGED AND DEDUPLICATED RESULTS:", collection_name)
    print("Unique chunks:", len(merged_results))
    print("=" * 75)

    if not merged_results:
        print("No matching chunks found.")
        return

    for item in merged_results:
        metadata = item.get("metadata") or {}

        print(f"\nCombined rank: {item['rank']}")
        print("Chunk ID:", item.get("id", "N/A"))
        print("Headline:", metadata.get("headline", "N/A"))
        print("Source:", metadata.get("source", "N/A"))
        print("Page:", metadata.get("page", "N/A"))
        print("Found by:", ", ".join(item["matched_queries"]))
        print("Original / rewritten ranks:", item["query_ranks"])
        print("RRF score:", round(item["rrf_score"], 6))
        print("Distances by query:", item["distances_by_query"])
        print("Content:", item.get("text", "")[:250])


# ---------------------------------------------------------------------------
# 5. DEMO: FOLLOW-UP QUESTION WITH CONVERSATION CONTEXT
# ---------------------------------------------------------------------------

def main() -> None:
    """Demonstrate dual retrieval using the same example as query_rewriter.py."""

    # These are earlier messages. The current question is kept separate below.
    conversation_history = [
        {
            "role": "user",
            "content": "What is Java inheritance?",
        },
        {
            "role": "assistant",
            "content": (
                "Java inheritance allows one class to acquire fields and "
                "methods from another class."
            ),
        },
        {
            "role": "user",
            "content": "What are its advantages?",
        },
        {
            "role": "assistant",
            "content": (
                "It supports code reuse, reduces repeated code, and can make "
                "programs easier to maintain."
            ),
        },
    ]

    # This question is ambiguous without the earlier conversation.
    current_question = "Give me an example."

    print("Starting SentinelRAG dual-query retrieval...")
    print("Collection:", COLLECTION_NAME)
    print("Top-K per query:", RETRIEVAL_K)

    # The constructor loads the embedding model, connects to ChromaDB,
    # and prepares the local Llama-based query rewriter.
    dual_retriever = DualQueryRetriever()

    result = dual_retriever.retrieve(
        original_question=current_question,
        conversation_history=conversation_history,
        collection_name=COLLECTION_NAME,
        top_k=RETRIEVAL_K,
    )

    print("\n" + "=" * 75)
    print("RETRIEVAL SUMMARY")
    print("=" * 75)
    print("Original question:", result["original_question"])
    print("Rewritten question:", result["rewritten_question"])
    print("Original results:", result["counts"]["original_results"])
    print("Rewritten results:", result["counts"]["rewritten_results"])
    print(
        "Total before deduplication:",
        result["counts"]["total_before_deduplication"],
    )
    print("Unique results:", result["counts"]["unique_results"])
    print("Duplicates removed:", result["counts"]["duplicates_removed"])

    display_merged_results(
        collection_name=result["collection_name"],
        merged_results=result["merged_results"],
    )

    print("\nMilestone 7 dual retrieval and deduplication test completed.")


# Run the demo only when this file is executed directly.
# Importing DualQueryRetriever from another file will not run the demo.
if __name__ == "__main__":
    main()
