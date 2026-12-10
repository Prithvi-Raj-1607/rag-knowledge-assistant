
from src.document_processing.loader import load_document
from src.document_processing.chunker import chunk_text

# Load the sample TXT document
documents = load_document("data/uploads/sample.txt")

# Generate chunks
chunks = chunk_text(
    documents,
    chunk_size=100,
    overlap=20,
)

print("Original document count:", len(documents))
print("Generated chunk count:", len(chunks))

for chunk in chunks:
    print("\nChunk index:", chunk["metadata"]["chunk_index"])
    print("Text:", chunk["text"])
    print("Metadata:", chunk["metadata"])

# Basic validation
assert len(chunks) > 1
assert chunks[0]["metadata"]["source"] == "sample.txt"
assert chunks[0]["metadata"]["chunk_index"] == 0
assert chunks[1]["metadata"]["chunk_index"] == 1

# Verify invalid configurations are rejected
try:
    chunk_text(documents, chunk_size=100, overlap=100)
    raise AssertionError("Invalid overlap was accepted")
except ValueError:
    pass

print("\nAll chunking tests passed!")
