from src.embeddings.indexing_service import DocumentIndexingService

# Create a separate vector database for testing
service = DocumentIndexingService(
    vector_db_directory="vector_db_test"
)

# Index the sample PDF
result = service.index_document(
    "data/uploads/sample.pdf"
)

print("\nIndexing Result:")
print(result)

# Validate the result
if result["status"] == "success":
    assert result["chunks_added"] > 0

elif result["status"] == "already_indexed":
    assert result["chunks_added"] == 0

assert result["total_vectors"] > 0

print("\nAll indexing service tests passed!")

# Test semantic retrieval from the indexed PDF
from src.retrieval.retriever import Retriever

retriever = Retriever(service.vector_store)

question = "What tasks can AI perform?"

results = retriever.retrieve(
    question=question,
    top_k=3,
)

print("\nRetrieval Question:", question)
print("\nRetrieved Results:")

for result in results:
    print("\nText:", result["text"])
    print("Similarity Score:", result["score"])
    print("Metadata:", result["metadata"])

assert len(results) > 0

print("\nSemantic retrieval test passed!")

# Test indexing a DOCX document
docx_result = service.index_document(
    "data/uploads/sample.docx"
)

print("\nDOCX Indexing Result:")
print(docx_result)

if docx_result["status"] == "success":
    assert docx_result["chunks_added"] > 0

elif docx_result["status"] == "already_indexed":
    assert docx_result["chunks_added"] == 0

else:
    raise AssertionError("DOCX indexing failed")

print("\nDOCX indexing test passed!")

# Test semantic retrieval from DOCX
docx_question = "What is deep learning?"

docx_results = retriever.retrieve(
    question=docx_question,
    top_k=3,
)

print("\nDOCX Retrieval Question:", docx_question)
print("\nRetrieved DOCX Results:")

for result in docx_results:
    print("\nText:", result["text"])
    print("Similarity Score:", result["score"])
    print("Metadata:", result["metadata"])

assert any(
    result["metadata"]["source"] == "sample.docx"
    for result in docx_results
)

print("\nDOCX semantic retrieval test passed!")
