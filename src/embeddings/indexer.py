
from src.document_processing.chunker import chunk_text
from src.embeddings.embedder import EmbeddingModel


class DocumentIndexer:
    """Convert documents into chunks and embeddings."""

    def __init__(self, embedder: EmbeddingModel | None = None):
        self.embedder = embedder or EmbeddingModel()

    def index_documents(
        self,
        documents: list[dict],
        chunk_size: int = 500,
        overlap: int = 100,
    ) -> dict:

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

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedder.generate_embeddings(texts)

        return {
            "chunks": chunks,
            "embeddings": embeddings,
        }
