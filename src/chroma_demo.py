# 1. Import libraries
import chromadb
from sentence_transformers import SentenceTransformer


# 2. Sample documents
documents = [
    "Java is a programming language used to build applications.",
    "Spring Boot is a Java framework used to develop backend applications.",
    "Bananas are a good source of potassium."
]


# 3. Give a unique ID to every document
ids = [
    "doc-001",
    "doc-002",
    "doc-003"
]


# 4. Store additional information
metadatas = [
    {"source": "java_notes.txt", "topic": "Java"},
    {"source": "spring_notes.txt", "topic": "Spring Boot"},
    {"source": "food_notes.txt", "topic": "Nutrition"}
]


# 5. Load embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


# 6. Convert documents into embeddings
document_embeddings = model.encode(
    documents,
    convert_to_numpy=True
)


# 7. Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)


# 8. Create or access a collection
collection = client.get_or_create_collection(
    name="sentinel_demo",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}}
)


# 9. Store documents, embeddings and metadata
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=document_embeddings.tolist(),
    metadatas=metadatas
)


# 10. Check how many documents are stored
print("\nTotal stored documents:", collection.count())


# 11. Ask a question
question = "Which Java framework helps build backend applications?"


# 12. Convert question into an embedding
query_embedding = model.encode(
    [question],
    convert_to_numpy=True
)


# 13. Search relevant documents
results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=1,
    include=["documents", "metadatas", "distances"]
)


# 14. Display search results
print("\nUser Question:", question)

print("\nRelevant Documents:")

for document, metadata, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):

    print("\nDocument:", document)
    print("Source:", metadata["source"])
    print("Topic:", metadata["topic"])
    print("Distance:", round(distance, 4))



print("\nChromaDB experiment completed!")