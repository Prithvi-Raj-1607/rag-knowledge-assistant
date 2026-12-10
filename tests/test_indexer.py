
from src.document_processing.loader import load_document
from src.embeddings.indexer import DocumentIndexer

# Step 1: Load a sample document
documents = load_document("data/uploads/sample.txt")

# Step 2: Initialize the indexer
indexer = DocumentIndexer()

# Step 3: Generate chunks and embeddings
result = indexer.index_documents(
    documents,
    chunk_size=100,
    overlap=20,
)

chunks = result["chunks"]
embeddings = result["embeddings"]

# Step 4: Display results
print("Original documents:", len(documents))
print("Generated chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i}:")
    print("Text:", chunk["text"][:80])
    print("Metadata:", chunk["metadata"])
    print("Vector dimensions:", len(embeddings[i]))

# Step 5: Validate
assert len(chunks) > 0
assert embeddings.shape == (len(chunks), 384)
assert len(chunks) == len(embeddings)

print("\nAll document indexer tests passed!")
