# 1. Import required libraries

import re
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer

from ingest import load_documents
from chunking import create_chunks


# 2. Configuration

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DATABASE_PATH = "./chroma_db"

COLLECTION_NAME = "baseline_docs"


# 3. Generate unique ID for every chunk

def generate_chunk_id(chunk):

    metadata = chunk["metadata"]

    source = Path(metadata["source"]).stem

    source = re.sub(r"[^a-zA-Z0-9_-]+", "_", source).lower()

    chunk_index = metadata["chunk_index"]

    page = metadata.get("page")

    if page is not None:

        return f"{source}_page_{page}_chunk_{chunk_index}"

    return f"{source}_chunk_{chunk_index}"


# 4. Main function

def main():

    # 5. Load original documents

    print("Loading documents...")

    documents = load_documents("data/knowledge_base")


    # 6. Generate chunks

    print("\nCreating chunks...")

    chunks = create_chunks(documents)

    print("Total chunks:", len(chunks))


    if not chunks:

        print("No chunks found!")

        return


    # 7. Extract text from chunks

    texts = [chunk["text"] for chunk in chunks]


    # 8. Generate unique IDs

    ids = [generate_chunk_id(chunk) for chunk in chunks]


    # 9. Extract metadata

    metadatas = [chunk["metadata"] for chunk in chunks]


    # 10. Load embedding model

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


    # 11. Generate embeddings

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        batch_size=32,
        show_progress_bar=True
    )

    print("Embedding shape:", embeddings.shape)


    # 12. Connect to ChromaDB

    print("\nConnecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=DATABASE_PATH
    )


    # 13. Create or access baseline collection

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}}
    )


    # 14. Store chunks and embeddings

    print("\nSaving chunks to ChromaDB...")

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )


    print("\nSuccessfully indexed documents!")

    print("Total stored chunks:", collection.count())


    # 15. Test semantic search

    question = "What is object oriented programming in Java?"

    print("\nUser Question:", question)


    query_embedding = model.encode(
        [question],
        convert_to_numpy=True
    )


    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )


    # 16. Display results

    print("\nRetrieved Documents:")

    for rank, (document, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):

        print(f"\nRank: {rank}")

        print("Source:", metadata["source"])

        print("Page:", metadata.get("page", "N/A"))

        print("Content:", document[:200])

        print("Distance:", round(distance, 4))


# 17. Execute main function

if __name__ == "__main__":

    main()