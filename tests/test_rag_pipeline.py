
from src.generation.rag_pipeline import RAGPipeline

# Step 1: Initialize the RAG pipeline
rag = RAGPipeline()

# Step 2: Ask a question
question = "What is supervised learning?"

result = rag.ask(
    question=question,
    top_k=3,
)

# Step 3: Display the answer
print("Question:", result["question"])

print("\nGenerated Answer:")
print(result["answer"])

# Step 4: Display source references
print("\nSources:")

for source in result["sources"]:
    print(source)

# Step 5: Validate the result
assert result["answer"]
assert len(result["sources"]) > 0

print("\nAll RAG pipeline tests passed!")

# Step 6: Test an unanswerable question
question = "Who invented the telephone?"

result = rag.ask(
    question=question,
    top_k=3,
)

print("\nUnanswerable Question:", question)
print("\nGenerated Answer:")
print(result["answer"])
