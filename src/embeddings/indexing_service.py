from src.document_processing.loader import (
    load_document,
    SUPPORTED_EXTENSIONS,
)
from src.embeddings.indexer import DocumentIndexer
from src.vector_store.faiss_store import FAISSVectorStore
from pathlib import Path
from src.embeddings.embedder import EmbeddingModel
import hashlib

class DocumentIndexingService:
    """Manage document loading, indexing and vector storage."""

    def __init__(
        self,
        vector_db_directory: str = "vector_db",
        embedder: EmbeddingModel | None = None,
    ):
        self.vector_db_directory = vector_db_directory

        # Initialize one shared embedding model
        self.embedder = embedder or EmbeddingModel()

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

        # Add hashes to previously indexed documents
        self.backfill_existing_hashes()

    def index_document(
        self,
        file_path: str,
        display_filename: str | None = None,
    ) -> dict:
        """Load, process and index a document."""

        # Step 1: Validate the document
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {file_path.suffix}"
            )

        file_name = display_filename or file_path.name

        # Step 2: Calculate document hash
        file_hash = self.calculate_file_hash(str(file_path))

        # Check whether identical content is already indexed
        existing_hashes = {
            chunk["metadata"].get("file_hash")
            for chunk in self.vector_store.chunks
        }

        if file_hash in existing_hashes:
            return {
                "status": "already_indexed",
                "message": "This document content has already been indexed.",
                "file": file_name,
                "chunks_added": 0,
                "total_vectors": self.vector_store.total_vectors(),
            }

        # Step 2: Load the document
        documents = load_document(file_path)

        # Preserve original and internal filenames
        for document in documents:
            document["metadata"]["file_hash"] = file_hash
            document["metadata"]["storage_filename"] = file_path.name
            document["metadata"]["source"] = file_name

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
    def calculate_file_hash(self, file_path: str) -> str:
        """Calculate the SHA-256 hash of a document."""

        sha256_hash = hashlib.sha256()

        with open(file_path, "rb") as file:
            for byte_block in iter(
                lambda: file.read(4096),
                b"",
            ):
                sha256_hash.update(byte_block)

        return sha256_hash.hexdigest()


    def backfill_existing_hashes(self):
        """Add SHA-256 hashes to previously indexed documents."""

        uploads_directory = Path("data/uploads")
        updated = False

        for chunk in self.vector_store.chunks:
            metadata = chunk["metadata"]
            storage_filename = metadata.get(
                "storage_filename",
                metadata["source"],
            )
            file_path = uploads_directory / storage_filename

            if "file_hash" not in metadata and file_path.exists():
                metadata["file_hash"] = self.calculate_file_hash(
                    str(file_path)
                )
                updated = True

        if updated:
            self.vector_store.save(self.vector_db_directory)
            print("Existing document hashes updated.")

    def delete_document(self, file_hash: str) -> dict:
        """Delete an indexed document and its uploaded file."""

    # Find the document before deleting its metadata
        matching_chunks = [
            chunk
            for chunk in self.vector_store.chunks
            if chunk["metadata"].get("file_hash") == file_hash
        ]

        if not matching_chunks:
            return {
                "status": "not_found",
                "message": "Document not found.",
                "chunks_deleted": 0,
            }

        metadata = matching_chunks[0]["metadata"]

        storage_filename = metadata.get(
            "storage_filename",
            metadata["source"],
        )

        uploads_directory = Path("data/uploads")
        file_path = uploads_directory / storage_filename

        # Delete document embeddings and metadata
        deleted_count = self.vector_store.delete_document(file_hash)

        # Save updated vector database
        self.vector_store.save(self.vector_db_directory)

        # Delete physical file only if its content hash matches
        file_deleted = False

        if file_path.exists():
            actual_hash = self.calculate_file_hash(str(file_path))

            if actual_hash == file_hash:
                file_path.unlink()
                file_deleted = True

        return {
            "status": "success",
            "message": "Document deleted successfully.",
            "chunks_deleted": deleted_count,
            "file_deleted": file_deleted,
            "total_vectors": self.vector_store.total_vectors(),
        }