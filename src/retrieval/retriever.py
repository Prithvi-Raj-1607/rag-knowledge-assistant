
from src.embeddings.embedder import EmbeddingModel
from src.vector_store.faiss_store import FAISSVectorStore


class Retriever:
    """Retrieve relevant document chunks for a user query."""

    def __init__(self, vector_store: FAISSVectorStore):
        self.embedder = EmbeddingModel()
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

        # Step 1: Convert the question into an embedding
        query_embedding = self.embedder.generate_embeddings(
            [question]
        )

        # Step 2: Search FAISS
        results = self.vector_store.search(
            query_embedding,
            top_k=top_k,
        )

        # Step 3: Format the retrieved results
        retrieved_chunks = []

        for result in results:

            # Ignore chunks below the minimum similarity score
            if result["score"] < min_score:
                continue

            chunk = result["chunk"]

            retrieved_chunks.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": result["score"],
            })

        return retrieved_chunks
