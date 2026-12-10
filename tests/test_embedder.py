
from src.embeddings.embedder import EmbeddingModel

# Initialize the embedding model
embedder = EmbeddingModel()

# Sample sentences
texts = [
    "Machine Learning is a branch of Artificial Intelligence.",
    "Artificial Intelligence enables computers to learn.",
    "I enjoy playing cricket and football.",
]

# Generate embeddings
embeddings = embedder.generate_embeddings(texts)

# Display results
print("Number of sentences:", len(texts))
print("Embedding shape:", embeddings.shape)
print("Embedding dimension:", embedder.get_embedding_dimension())

# Validate embeddings
assert embeddings.shape == (3, 384)
assert embedder.get_embedding_dimension() == 384

print("\nAll embedding tests passed!")
