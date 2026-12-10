
from src.document_processing.chunker import chunk_text
from src.embeddings.embedder import EmbeddingModel


class DocumentIndexer:
    """Convert documents into chunks and embeddings."""

    def __init__(self):
        self.embedder = EmbeddingModel()

    def index_documents(
        self,
        documents: list[dict],
        chunk_size: int = 500,
        overlap: int = 100,
    ) -> dict:

        # Step 1: Split documents into chunks
        chunks = chunk_text(
            documents,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        if not chunks:
            return {
                "chunks": [],
                "embeddings": [],
            }

        # Step 2: Extract text from each chunk
        texts = [chunk["text"] for chunk in chunks]

        # Step 3: Generate embeddings
        embeddings = self.embedder.generate_embeddings(texts)

        # Step 4: Return chunks and their embeddings
        return {
            "chunks": chunks,
            "embeddings": embeddings,
        }
