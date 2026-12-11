
from src.embeddings.embedder import EmbeddingModel
from src.vector_store.faiss_store import FAISSVectorStore


class Retriever:
    """Retrieve relevant document chunks for a user query."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedder: EmbeddingModel | None = None,
    ):
        self.embedder = embedder or EmbeddingModel()
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        min_score: float = 0.50,
    ) -> list[dict]:
        """Find the most relevant chunks for a question."""

        if not question.strip():
            raise ValueError("Question cannot be empty")

        query_embedding = self.embedder.generate_embeddings(
            [question]
        )

        results = self.vector_store.search(
            query_embedding,
            top_k=top_k,
        )

        retrieved_chunks = []

        for result in results:
            if result["score"] < min_score:
                continue

            chunk = result["chunk"]

            retrieved_chunks.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": result["score"],
            })

        return retrieved_chunks
