
from src.embeddings.embedder import EmbeddingModel
from src.vector_store.faiss_store import FAISSVectorStore
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    """Retrieve relevant chunks using hybrid semantic and keyword search."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedder: EmbeddingModel | None = None,
    ):
        self.embedder = embedder or EmbeddingModel()
        self.vector_store = vector_store
        self.vectorizer = None
        self.document_matrix = None
        self.keyword_index_signature = None

    def _build_keyword_index(self):
        """Build and cache the TF-IDF document matrix."""

        chunks = self.vector_store.chunks
        texts = [chunk["text"] for chunk in chunks]
        self.keyword_index_signature = tuple(id(chunk) for chunk in chunks)

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.document_matrix = self.vectorizer.fit_transform(texts)

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        min_score: float = 0.50,
    ) -> list[dict]:
        """Combine FAISS and TF-IDF rankings using Reciprocal Rank Fusion."""

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        chunks = self.vector_store.chunks

        if not chunks:
            return []

        # Semantic retrieval using FAISS
        query_embedding = self.embedder.generate_embeddings([question])

        semantic_results = self.vector_store.search(
            query_embedding,
            top_k=len(chunks),
        )

        semantic_ranks = {
            id(result["chunk"]): rank
            for rank, result in enumerate(semantic_results, start=1)
        }

        semantic_scores = {
            id(result["chunk"]): result["score"]
            for result in semantic_results
        }

        # Keyword retrieval using cached TF-IDF
        current_signature = tuple(id(chunk) for chunk in chunks)

        if (
            self.vectorizer is None
            or self.document_matrix is None
            or self.keyword_index_signature != current_signature
        ):
            self._build_keyword_index()

        query_vector = self.vectorizer.transform([question])

        keyword_scores = cosine_similarity(
            query_vector,
            self.document_matrix,
        ).flatten()

        keyword_order = keyword_scores.argsort()[::-1]

        keyword_ranks = {
            int(index): rank
            for rank, index in enumerate(keyword_order, start=1)
            if keyword_scores[index] > 0
        }

        # Reciprocal Rank Fusion
        rrf_constant = 60
        combined_results = []

        for index, chunk in enumerate(chunks):
            semantic_rank = semantic_ranks.get(id(chunk))
            keyword_rank = keyword_ranks.get(index)

            combined_score = 0.0

            if semantic_rank is not None:
                combined_score += 1 / (rrf_constant + semantic_rank)

            if keyword_rank is not None:
                combined_score += 1 / (rrf_constant + keyword_rank)

            if combined_score == 0:
                continue

            semantic_score = semantic_scores.get(id(chunk), 0.0)

            if semantic_score < min_score and keyword_scores[index] == 0:
                continue

            combined_results.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": semantic_scores.get(id(chunk), 0.0),
                "keyword_score": float(keyword_scores[index]),
                "combined_score": combined_score,
            })

        combined_results.sort(
            key=lambda result: result["combined_score"],
            reverse=True,
        )

        return combined_results[:top_k]
