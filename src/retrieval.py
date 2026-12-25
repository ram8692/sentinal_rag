"""SentinelRAG - Reusable vector retrieval engine.

Run this script from the PROJECT ROOT:
    python src/retrieval.py

What this file does:
    1. Accepts a user's normal-language question.
    2. Converts the question into an embedding using the SAME model used
       during indexing (all-MiniLM-L6-v2).
    3. Searches a selected ChromaDB collection using cosine distance.
    4. Optionally filters results using metadata, for example source=Java.pdf.
    5. Returns results in a simple, consistent Python structure.

Important:
    - This file only READS from ChromaDB. It does not add, update, or delete data.
    - It expects these collections to have already been created:
          baseline_docs  (by index_baseline.py)
          pro_docs       (by index_pro.py)
"""

from __future__ import annotations

from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# 1. PROJECT SETTINGS
# ---------------------------------------------------------------------------

# Use exactly the same embedding model that was used to index the documents.
# Why? A question and a stored document must be converted into the same
# vector space before ChromaDB can compare them meaningfully.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# This is the folder where PersistentClient stored the ChromaDB database.
# Run this script from the project root so this relative path points correctly.
DATABASE_PATH = "./chroma_db"

# Number of most relevant chunks to ask ChromaDB for by default.
# The PRD retrieval stage uses 20 candidates. Later reranking will reduce them
# to a smaller final set (for example, 8 chunks).
DEFAULT_TOP_K = 20

# A question we use when running this file directly to test retrieval.
TEST_QUERY = "What is object oriented programming in Java?"

# These are the two collections created by our indexing scripts.
COLLECTION_NAMES = ("baseline_docs", "pro_docs")


class VectorRetriever:
    """A reusable helper for searching SentinelRAG's ChromaDB collections.

    We load the embedding model and connect to ChromaDB once when this class
    is created. Then we can call retrieve() many times without loading the
    model again for every question.
    """

    def __init__(self) -> None:
        # Load the model into memory. This is the same model used in
        # index_baseline.py and index_pro.py.
        print("Loading embedding model...")
        self.model = SentenceTransformer(MODEL_NAME, device="cpu")

        # Connect to the existing on-disk database.
        # PersistentClient reads the database saved in ./chroma_db.
        print("Connecting to persistent ChromaDB...")
        self.client = chromadb.PersistentClient(path=DATABASE_PATH)

    def retrieve(
        self,
        query: str,
        collection_name: str = "pro_docs",
        top_k: int = DEFAULT_TOP_K,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Find the most relevant chunks for one user question.

        Args:
            query:
                The question typed by the user, e.g. "What is Java inheritance?"

            collection_name:
                Which collection should be searched: "baseline_docs" or
                "pro_docs".

            top_k:
                Maximum number of results to return. For example, top_k=20
                asks ChromaDB for up to 20 matching chunks.

            where:
                Optional metadata filter. Example:
                    {"source": "Java.pdf"}
                This means: only search chunks whose source metadata is Java.pdf.

        Returns:
            A list of dictionaries. Every dictionary represents one retrieved
            chunk and contains its rank, ID, text, metadata, and cosine distance.
        """

        # Reject an empty question. Searching for an empty string is not useful.
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        # top_k must be a positive whole number. bool is a subclass of int in
        # Python, so we reject bool explicitly as well.
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        # 1) Open the requested collection.
        # get_collection() opens an existing collection; it does not create one.
        try:
            collection = self.client.get_collection(name=collection_name)
        except Exception as exc:
            # Show the user which collections are currently available.
            available = self.client.list_collections()
            available_names = [
                item.name if hasattr(item, "name") else str(item)
                for item in available
            ]
            raise ValueError(
                f"Collection '{collection_name}' was not found. "
                f"Available collections: {available_names}. "
                "Run the relevant indexing script first."
            ) from exc

        # 2) Check how many chunks are stored in this collection.
        stored_count = collection.count()

        # If no chunks are stored, return an empty list instead of trying to
        # run a vector search against an empty collection.
        if stored_count == 0:
            return []

        # 3) Convert the user's question into an embedding (a list of numbers).
        # [query.strip()] is a one-item list because encode() accepts a batch
        # of sentences. For this project, one question produces shape (1, 384).
        query_embedding = self.model.encode(
            [query.strip()],
            convert_to_numpy=True,
        )

        # 4) Prepare the ChromaDB search request.
        # We cannot request more results than the number of stored records.
        query_args: dict[str, Any] = {
            "query_embeddings": query_embedding.tolist(),
            "n_results": min(top_k, stored_count),
            "include": ["documents", "metadatas", "distances"],
        }

        # 5) Add a metadata filter only when the caller provides one.
        # Example: where={"source": "Java.pdf"}.
        if where is not None:
            query_args["where"] = where

        # 6) Ask ChromaDB to find the closest stored vectors to the question.
        response = collection.query(**query_args)

        # ChromaDB supports searching for multiple questions at once. Therefore,
        # its response is nested: [first question's results]. Since we search
        # only one question, [0] gives us that question's result lists.
        ids = response.get("ids", [[]])[0]
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]

        # 7) Convert ChromaDB's parallel lists into a list of easy-to-use
        # dictionaries. For example, ID, text, metadata and distance at index 0
        # all describe the same retrieved chunk.
        results: list[dict[str, Any]] = []

        for rank, (chunk_id, document, metadata, distance) in enumerate(
            zip(ids, documents, metadatas, distances),
            start=1,
        ):
            results.append(
                {
                    "rank": rank,
                    "id": chunk_id,
                    "text": document or "",
                    "metadata": metadata or {},
                    # ChromaDB returns cosine DISTANCE, not a percentage score.
                    # With cosine distance, a smaller value means closer vectors.
                    "distance": float(distance),
                }
            )

        return results


def display_results(
    collection_name: str,
    results: list[dict[str, Any]],
) -> None:
    """Print retrieved chunks in a readable format for a human to inspect."""

    print("\n" + "=" * 65)
    print("Collection:", collection_name)
    print("Number of results:", len(results))
    print("=" * 65)

    if not results:
        print("No matching results found.")
        return

    for item in results:
        metadata = item["metadata"]

        print(f"\nRank: {item['rank']}")
        print("Chunk ID:", item["id"])
        print("Headline:", metadata.get("headline", "N/A"))
        print("Source:", metadata.get("source", "N/A"))
        print("Page:", metadata.get("page", "N/A"))
        print("Cosine distance:", round(item["distance"], 4))
        print("Content:", item["text"][:250])


def main() -> None:
    """Run a small demo: search the same question in Baseline and Pro."""

    # Load the model and connect to ChromaDB once.
    retriever = VectorRetriever()

    print("\nUser question:", TEST_QUERY)
    print("Requested Top-K:", DEFAULT_TOP_K)

    # Search both collections with the exact same question and settings.
    # This lets us inspect their results side by side. It is not yet a formal
    # quality benchmark; later we will use a golden evaluation dataset.
    for collection_name in COLLECTION_NAMES:
        results = retriever.retrieve(
            query=TEST_QUERY,
            collection_name=collection_name,
            top_k=DEFAULT_TOP_K,
        )
        display_results(collection_name, results)

    # OPTIONAL: Uncomment these lines to search only one source file.
    # This is metadata filtering. It does not change the question embedding;
    # it restricts which stored chunks ChromaDB is allowed to return.
    #
    # java_only_results = retriever.retrieve(
    #     query=TEST_QUERY,
    #     collection_name="pro_docs",
    #     top_k=DEFAULT_TOP_K,
    #     where={"source": "Java.pdf"},
    # )
    # display_results("pro_docs - Java.pdf only", java_only_results)


# This condition means: run main() only when this file is executed directly.
# If another Python file imports VectorRetriever, the demo will not run
# automatically.
if __name__ == "__main__":
    main()
