# 1. Import the Sentence Transformer library
from sentence_transformers import SentenceTransformer

# 2. Import cosine similarity function
from sklearn.metrics.pairwise import cosine_similarity

# 3. Create some example sentences
sentences = [
    "Java is a programming language used to build applications.",
    "Java is used by developers to create software.",
    "Bananas are a good source of potassium."
]

# 4. Load our embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Model loaded successfully!")

# 5. Convert sentences into numerical vectors
embeddings = model.encode(
    sentences,
    convert_to_numpy=True
)

# 6. Display embedding information
print("\nEmbedding shape:", embeddings.shape)

# 7. Display the first five numbers of each embedding
for sentence, vector in zip(sentences, embeddings):

    print("\nOriginal sentence:", sentence)

    print("First five embedding numbers:", vector[:5])

# 8. Calculate semantic similarity
similarity_matrix = cosine_similarity(embeddings)

# 9. Display similarity results
print("\nSimilarity Matrix:")

print(similarity_matrix.round(3))