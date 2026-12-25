"""Index LLM-generated semantic chunks into the ChromaDB 'pro_docs' collection.

Run this script from the project root:
    python src/index_pro.py

Expected input:
    data/semantic_chunks_preview.json

Beginner-friendly overview:
    1. Read the semantic chunks that semantic_ingest.py created.
    2. Clean/check each chunk so it has text and metadata.
    3. Give every chunk a repeatable unique ID.
    4. Convert each chunk's text into a numerical embedding.
    5. Save the text, embedding, ID and metadata in ChromaDB.
    6. Convert a test question into an embedding and search for similar chunks.

This is the Pro index. The baseline index uses fixed-size chunks; this index
uses meaning-based chunks produced by the local LLM.
"""

# ---------------------------------------------------------------------------
# 1. IMPORTS: bring in tools that this file needs
# ---------------------------------------------------------------------------

import json                 # Read JSON files and convert Python data to JSON text.
import re                   # Clean source names so they are safe to use in IDs.
from pathlib import Path    # Work with file/folder paths in a cross-platform way.
from typing import Any      # Type hint: a value whose exact type may vary.

import chromadb             # Vector database used to store and search embeddings.
from sentence_transformers import SentenceTransformer  # Text -> embedding model.


# ---------------------------------------------------------------------------
# 2. CONFIGURATION: settings we may want to change in one place
# ---------------------------------------------------------------------------

# This is the same embedding model used by index_baseline.py.
# Keeping the model the same makes the baseline-vs-pro comparison fairer.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ChromaDB will keep its database files in this folder.
# PersistentClient means the data remains after the Python script exits.
DATABASE_PATH = "./chroma_db"

# A collection is like a separate table/box inside the ChromaDB database.
# baseline_docs stores fixed-size chunks; pro_docs stores semantic chunks.
COLLECTION_NAME = "pro_docs"

# semantic_ingest.py previously saved the LLM-generated chunks here.
SEMANTIC_CHUNKS_PATH = "data/semantic_chunks_preview.json"

# Process up to 32 chunks per batch rather than encoding every chunk at once.
# This helps control memory use when the knowledge base becomes larger.
BATCH_SIZE = 32

# A sample question used at the end to check that search works.
TEST_QUERY = "What is object oriented programming in Java?"


# ---------------------------------------------------------------------------
# 3. LOAD AND CHECK SEMANTIC CHUNKS
# ---------------------------------------------------------------------------

def load_semantic_chunks(json_path: str) -> list[dict[str, Any]]:
    """Read semantic chunks from JSON and skip records that are malformed.

    A valid item should look roughly like this:
    {
        "text": "A class is a blueprint for creating objects.",
        "headline": "Classes in Java",
        "summary": "Explains what a class represents.",
        "metadata": {"source": "Java.pdf", "page": 3, "chunk_index": 0}
    }

    The function returns a cleaned list in a consistent format.
    """

    # Example: Path("data/semantic_chunks_preview.json") represents that file.
    path = Path(json_path)

    # Stop with a helpful message if the earlier semantic-ingestion step
    # has not created the JSON file yet.
    if not path.exists():
        raise FileNotFoundError(
            f"Semantic chunks file not found: {path}\n"
            "Run 'python src/semantic_ingest.py' first to generate it."
        )

    # Read the file as text, then parse that text into Python objects.
    try:
        raw_chunks = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        # For example, a missing comma in the JSON would cause this error.
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    # We expect the JSON root to be a list: [chunk1, chunk2, chunk3, ...].
    if not isinstance(raw_chunks, list):
        raise ValueError("Expected the JSON root to be a list of semantic chunks.")

    valid_chunks: list[dict[str, Any]] = []

    # Check each item separately. 'position' is its position in the JSON list.
    for position, raw_chunk in enumerate(raw_chunks):

        # Each item must be an object/dictionary, not a string or a number.
        if not isinstance(raw_chunk, dict):
            print(f"Skipping item {position}: expected a JSON object.")
            continue

        # Our current semantic_ingest.py saves the chunk text under "text".
        # The fallback supports another common field name, "original_text".
        text = raw_chunk.get("text") or raw_chunk.get("original_text")

        # A chunk without useful text cannot be embedded or searched.
        if not isinstance(text, str) or not text.strip():
            print(f"Skipping item {position}: missing chunk text.")
            continue

        # Metadata is information ABOUT the chunk (source file, page, etc.).
        raw_metadata = raw_chunk.get("metadata") or {}

        if not isinstance(raw_metadata, dict):
            print(f"Skipping item {position}: metadata must be an object.")
            continue

        # Copy metadata so we can safely add default values without changing
        # the original dictionary that was read from the JSON file.
        metadata = dict(raw_metadata)

        # Add safe defaults if the source JSON did not provide these fields.
        metadata.setdefault("source", "unknown_source")
        metadata.setdefault("chunk_index", position)

        # Save every valid item in one predictable structure.
        valid_chunks.append(
            {
                "text": text.strip(),
                "headline": str(raw_chunk.get("headline") or "Untitled chunk"),
                "summary": str(raw_chunk.get("summary") or ""),
                "metadata": metadata,
            }
        )

    # If every item was malformed, there is nothing to index.
    if not valid_chunks:
        raise ValueError("No valid semantic chunks found in the JSON file.")

    return valid_chunks


# ---------------------------------------------------------------------------
# 4. CREATE A REPEATABLE UNIQUE ID FOR EACH CHUNK
# ---------------------------------------------------------------------------

def generate_semantic_chunk_id(chunk: dict[str, Any]) -> str:
    """Build a stable ID using source file, page number and chunk number.

    Example:
        source = "Java.pdf", page = 2, chunk_index = 4
        ID = "java_page_2_semantic_chunk_4"

    A repeatable ID means rerunning the script updates the same record instead
    of creating a new copy with a random ID.
    """

    metadata = chunk["metadata"]

    # Path("Java.pdf").stem gives "Java" (the extension is removed).
    source_name = Path(str(metadata.get("source", "unknown_source"))).stem

    # Replace spaces and punctuation with underscores, then lowercase it.
    # Example: "Java Notes 2026.pdf" -> "java_notes_2026".
    source_slug = re.sub(
        r"[^a-zA-Z0-9_-]+", "_", source_name
    ).strip("_").lower()
    source_slug = source_slug or "unknown_source"

    page = metadata.get("page")
    chunk_index = metadata.get("chunk_index", 0)

    # Ensure the chunk number is an integer so IDs are consistent.
    try:
        chunk_index = int(chunk_index)
    except (TypeError, ValueError):
        raise ValueError(
            f"Invalid chunk_index for source '{source_name}': {chunk_index!r}"
        )

    # Include the page when the source is a paginated document such as a PDF.
    if page is not None:
        return f"{source_slug}_page_{page}_semantic_chunk_{chunk_index}"

    # Text files may not have a page number, so use source + chunk number.
    return f"{source_slug}_semantic_chunk_{chunk_index}"


# ---------------------------------------------------------------------------
# 5. PREPARE METADATA THAT CHROMADB CAN STORE
# ---------------------------------------------------------------------------

def make_chroma_metadata(
    chunk: dict[str, Any]
) -> dict[str, str | int | float | bool]:
    """Combine useful chunk details into ChromaDB-compatible metadata.

    ChromaDB metadata values should be simple scalar values such as strings,
    numbers or booleans. If a value is a list/dictionary, convert it to JSON text.
    """

    metadata = dict(chunk["metadata"])

    # Add semantic fields so search results can tell us what the chunk is about.
    metadata["headline"] = chunk["headline"]
    metadata["summary"] = chunk["summary"]
    metadata["chunking_strategy"] = "llm_semantic"

    clean_metadata: dict[str, str | int | float | bool] = {}

    for key, value in metadata.items():

        # Do not store fields whose value is None (no useful value).
        if value is None:
            continue

        # These are simple values ChromaDB can store directly.
        if isinstance(value, (str, int, float, bool)):
            clean_metadata[str(key)] = value
        else:
            # Example: a list or dictionary becomes a JSON-formatted string.
            clean_metadata[str(key)] = json.dumps(value, ensure_ascii=False)

    return clean_metadata


# ---------------------------------------------------------------------------
# 6. MAIN WORKFLOW: run the complete indexing process
# ---------------------------------------------------------------------------

def main() -> None:

    # STEP A: Read semantic chunks produced earlier by semantic_ingest.py.
    print("Loading semantic chunks...")
    chunks = load_semantic_chunks(SEMANTIC_CHUNKS_PATH)
    print("Valid semantic chunks:", len(chunks))

    # STEP B: Split the chunk records into four lists for ChromaDB:
    # texts     = the actual content to search
    # ids       = unique names/keys for each chunk
    # metadatas = source, page, headline, summary, etc.
    texts = [chunk["text"] for chunk in chunks]
    ids = [generate_semantic_chunk_id(chunk) for chunk in chunks]
    metadatas = [make_chroma_metadata(chunk) for chunk in chunks]

    # IDs must be unique. Two chunks with the same ID could overwrite each other.
    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate semantic chunk IDs were generated. "
            "Check source, page and chunk_index values in the JSON file."
        )

    print("Unique IDs generated:", len(ids))

    # STEP C: Load the model that converts text into numerical vectors.
    # Example: a sentence becomes a list of 384 numbers with this model.
    # Use the same model as baseline indexing for a fair comparison.
    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # STEP D: Open the persistent ChromaDB database folder.
    # The folder is on disk, so the collection is available after this script ends.
    print("\nConnecting to ChromaDB...")
    client = chromadb.PersistentClient(path=DATABASE_PATH)

    # STEP E: Open the Pro collection, or create it if it does not exist.
    # It is separate from 'baseline_docs' but lives in the same database folder.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        # We provide embeddings ourselves, so ChromaDB does not need an
        # automatic embedding function for this collection.
        embedding_function=None,
        # Use cosine distance when comparing a stored vector with a query vector.
        configuration={"hnsw": {"space": "cosine"}},
    )

    # STEP F: Convert chunks to embeddings and save them in small batches.
    # With 23 chunks and BATCH_SIZE=32, this run uses one batch.
    # With 100 chunks, it would use batches 1-32, 33-64, 65-96, and 97-100.
    print("\nGenerating embeddings and saving semantic chunks...")

    for start in range(0, len(chunks), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(chunks))

        # Select the current batch from each matching list.
        batch_texts = texts[start:end]
        batch_ids = ids[start:end]
        batch_metadatas = metadatas[start:end]

        # Turn each text into a vector (a list of numbers).
        # The returned array has one vector per chunk.
        embeddings = model.encode(
            batch_texts,
            convert_to_numpy=True,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )

        # Save each chunk's ID, text, vector and metadata together.
        # upsert = insert if new; update if this ID already exists.
        collection.upsert(
            ids=batch_ids,
            documents=batch_texts,
            embeddings=embeddings.tolist(),
            metadatas=batch_metadatas,
        )

        print(f"Indexed chunks: {end}/{len(chunks)}")

    # Show how many records are currently in the Pro collection.
    print("\nPro indexing completed.")
    print("Collection:", COLLECTION_NAME)
    print("Chunks in collection:", collection.count())

    # STEP G: Test the collection with a sample question.
    # We must embed the question using the SAME model used for the documents.
    print("\nTesting semantic retrieval...")
    print("Query:", TEST_QUERY)

    query_embedding = model.encode(
        [TEST_QUERY],             # A list because encode expects a collection of texts.
        convert_to_numpy=True,
    )

    # Ask for up to 3 results. If the collection has only 1 or 2, request fewer.
    result_count = min(3, collection.count())

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=result_count,
        include=["documents", "metadatas", "distances"],
    )

    # STEP H: Print the retrieved chunks in relevance order.
    print("\nTop retrieved semantic chunks:")

    # ChromaDB wraps results in an outer list because one query was submitted.
    # [0] means: get the results for the first (and only) question.
    for rank, (document, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        print(f"\nRank: {rank}")
        print("Headline:", metadata.get("headline", "N/A"))
        print("Source:", metadata.get("source", "N/A"))
        print("Page:", metadata.get("page", "N/A"))
        print("Summary:", metadata.get("summary", "N/A"))
        print("Content:", document[:250])
        # For cosine distance, a smaller distance means a closer match.
        print("Cosine distance:", round(float(distance), 4))

    print("\nMilestone 4 indexing and retrieval test completed.")


# Python runs main() only when this file is executed directly.
# Importing this file from another Python file will not automatically run it.
if __name__ == "__main__":
    main()
