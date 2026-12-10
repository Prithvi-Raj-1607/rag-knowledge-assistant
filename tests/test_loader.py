
from src.document_processing.loader import load_document

files = [
    "data/uploads/sample.txt",
    "data/uploads/sample.pdf",
    "data/uploads/sample.docx",
]

for file_path in files:
    documents = load_document(file_path)

    print(f"\nTesting: {file_path}")
    print("Extracted documents:", len(documents))

    for document in documents:
        print("Content:", document["text"][:150])
        print("Metadata:", document["metadata"])

    assert len(documents) > 0

print("\nAll document loader tests passed!")
