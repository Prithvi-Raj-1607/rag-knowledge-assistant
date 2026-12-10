
from src.document_processing.loader import load_document
from src.embeddings.indexer import DocumentIndexer
from src.embeddings.embedder import EmbeddingModel
from src.vector_store.faiss_store import FAISSVectorStore

# Step 1: Load a document
documents = load_document("data/uploads/sample.txt")

# Step 2: Generate chunks and embeddings
indexer = DocumentIndexer()

indexed_data = indexer.index_documents(
    documents,
    chunk_size=100,
    overlap=20,
)

chunks = indexed_data["chunks"]
embeddings = indexed_data["embeddings"]

# Step 3: Create the FAISS vector store
vector_store = FAISSVectorStore(dimension=384)

# Step 4: Add embeddings
vector_store.add_embeddings(embeddings, chunks)

print("Stored vectors:", vector_store.total_vectors())

# Step 5: Convert a question into an embedding
embedder = EmbeddingModel()

question = "What is supervised learning?"

query_embedding = embedder.generate_embeddings([question])

# Step 6: Search for similar chunks
results = vector_store.search(
    query_embedding,
    top_k=3,
)

print("\nSearch question:", question)
print("\nRetrieved results:")

for result in results:
    print("\nSimilarity score:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"])
    print("Metadata:", result["chunk"]["metadata"])

# Step 7: Validate
assert vector_store.total_vectors() == len(chunks)
assert len(results) == 3
assert all("chunk" in result and "score" in result for result in results)


# Step 8: Save the vector database
vector_store.save("vector_db")

print("\nVector database saved successfully!")

# Step 9: Create a fresh vector store
new_vector_store = FAISSVectorStore(dimension=384)

# Step 10: Load saved data
new_vector_store.load("vector_db")

print("Restored vectors:", new_vector_store.total_vectors())

# Step 11: Search using the restored database
restored_results = new_vector_store.search(
    query_embedding,
    top_k=3,
)

print("\nResults after loading from disk:")

for result in restored_results:
    print("Score:", round(result["score"], 4))
    print("Text:", result["chunk"]["text"][:80])

# Step 12: Validate persistence
assert new_vector_store.total_vectors() == len(chunks)
assert len(restored_results) == 3

# Original and restored search results should match
for original, restored in zip(results, restored_results):
    assert original["chunk"] == restored["chunk"]
    assert abs(original["score"] - restored["score"]) < 1e-5

print("\nPersistence tests passed!")

print("\nAll FAISS vector store tests passed!")
