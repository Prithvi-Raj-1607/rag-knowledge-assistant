from src.generation.rag_pipeline import RAGPipeline

# Initialize RAG using the test database
rag = RAGPipeline(
    vector_db_directory="vector_db_test"
)

# Test 1: Ask a question about the PDF
pdf_question = "What tasks can AI perform?"

pdf_result = rag.ask(pdf_question)

print("\nPDF Question:", pdf_question)
print("\nGenerated Answer:")
print(pdf_result["answer"])

print("\nPDF Sources:")
for source in pdf_result["sources"]:
    print(source)

assert pdf_result["answer"]
assert any(
    source["file"] == "sample.pdf"
    for source in pdf_result["sources"]
)

# Test 2: Ask a question about the DOCX
docx_question = "What is deep learning?"

docx_result = rag.ask(docx_question)

print("\nDOCX Question:", docx_question)
print("\nGenerated Answer:")
print(docx_result["answer"])

print("\nDOCX Sources:")
for source in docx_result["sources"]:
    print(source)

assert docx_result["answer"]
assert any(
    source["file"] == "sample.docx"
    for source in docx_result["sources"]
)

print("\nAll RAG integration tests passed!")
