
from src.vector_store.faiss_store import FAISSVectorStore
from src.retrieval.retriever import Retriever

# Step 1: Load the saved FAISS database
vector_store = FAISSVectorStore(dimension=384)
vector_store.load("vector_db")

# Step 2: Initialize the retriever
retriever = Retriever(vector_store)

# Step 3: Ask a question
question = "What is supervised learning?"

results = retriever.retrieve(
    question,
    top_k=3,
)

# Step 4: Display retrieved information
print("Question:", question)
print("\nRetrieved chunks:", len(results))

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Similarity score:", round(result["score"], 4))
    print("Text:", result["text"])
    print("Source:", result["metadata"]["source"])
    print("Page:", result["metadata"]["page"])

# Step 5: Validate results
assert 0 < len(results) <= 3
assert all(result["score"] >= 0.0 for result in results)
assert all("keyword_score" in result for result in results)
assert all("combined_score" in result for result in results)
assert all("text" in result for result in results)
assert all("metadata" in result for result in results)
assert all("score" in result for result in results)

# Verify empty questions are rejected
try:
    retriever.retrieve("   ")
    raise AssertionError("Empty question was accepted")
except ValueError:
    pass

print("\nAll retriever tests passed!")
