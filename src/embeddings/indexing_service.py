from src.document_processing.loader import load_document
from src.embeddings.indexer import DocumentIndexer
from src.vector_store.faiss_store import FAISSVectorStore
from pathlib import Path
from src.embeddings.embedder import EmbeddingModel

class DocumentIndexingService:
    """Manage document loading, indexing and vector storage."""

    def __init__(self, vector_db_directory: str = "vector_db"):
        self.vector_db_directory = vector_db_directory

        # Initialize one shared embedding model
        self.embedder = EmbeddingModel()

        # Pass the shared model to the document indexer
        self.indexer = DocumentIndexer(embedder=self.embedder)

        # Initialize the FAISS vector store
        self.vector_store = FAISSVectorStore(dimension=384)

        # Load an existing vector database if available
        try:
            self.vector_store.load(self.vector_db_directory)
            print("Existing vector database loaded.")

        except FileNotFoundError:
            print("No existing vector database found. Starting fresh.")

    def index_document(self, file_path: str) -> dict:
        """Load, process and index a document."""

        # Step 1: Load the document
        documents = load_document(file_path)

        # Check whether this document is already indexed
        file_name = Path(file_path).name

        existing_sources = {
            chunk["metadata"]["source"]
            for chunk in self.vector_store.chunks
        }

        if file_name in existing_sources:
            return {
                "status": "already_indexed",
                "message": "This document has already been indexed.",
                "file": file_name,
                "chunks_added": 0,
                "total_vectors": self.vector_store.total_vectors(),
            }

        if not documents:
            return {
                "status": "failed",
                "message": "No text found in the document.",
                "chunks_added": 0,
            }

        # Step 2: Generate chunks and embeddings
        indexed_data = self.indexer.index_documents(documents)

        chunks = indexed_data["chunks"]
        embeddings = indexed_data["embeddings"]

        if not chunks:
            return {
                "status": "failed",
                "message": "No text chunks generated.",
                "chunks_added": 0,
            }

        # Step 3: Store embeddings in FAISS
        self.vector_store.add_embeddings(embeddings, chunks)

        # Step 4: Save the updated vector database
        self.vector_store.save(self.vector_db_directory)

        # Step 5: Return indexing information
        return {
            "status": "success",
            "message": "Document indexed successfully.",
            "file": file_path,
            "chunks_added": len(chunks),
            "total_vectors": self.vector_store.total_vectors(),
        }
