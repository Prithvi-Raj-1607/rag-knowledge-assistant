import json
from pathlib import Path
import faiss
import numpy as np



class FAISSVectorStore:
    """Store and search document embeddings using FAISS."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

        # Create a FAISS index using cosine similarity.
        self.index = faiss.IndexFlatIP(dimension)

        # Keep the original chunks in the same order as vectors.
        self.chunks = []

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        chunks: list[dict],
    ):
        """Add embeddings and their corresponding chunks."""

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        if len(embeddings) != len(chunks):
            raise ValueError("Each embedding must have a matching chunk")

        if len(embeddings) == 0:
            return

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[dict]:
        """Retrieve the most similar chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if self.index.ntotal == 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        ).reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension mismatch")

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k,
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            results.append({
                "chunk": self.chunks[index],
                "score": float(score),
            })

        return results

    def total_vectors(self) -> int:
        """Return the total number of stored vectors."""

        return self.index.ntotal

    def delete_document(self, file_hash: str) -> int:
        """Delete all chunks belonging to a document."""

        if not file_hash:
            raise ValueError("Document hash cannot be empty")

        # Find chunks that should be retained
        remaining_indices = [
            index
            for index, chunk in enumerate(self.chunks)
            if chunk["metadata"].get("file_hash") != file_hash
        ]

        deleted_count = len(self.chunks) - len(remaining_indices)

        if deleted_count == 0:
            return 0

        # Reconstruct embeddings for remaining chunks
        remaining_embeddings = np.array([
            self.index.reconstruct(index)
            for index in remaining_indices
        ], dtype=np.float32)

        remaining_chunks = [
            self.chunks[index]
            for index in remaining_indices
        ]

        # Rebuild the FAISS index
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks = []

        if len(remaining_embeddings) > 0:
            self.add_embeddings(
                remaining_embeddings,
                remaining_chunks,
            )

        return deleted_count


    def save(self, directory: str = "vector_db"):
        """Save the FAISS index and chunk metadata to disk."""

        directory_path = Path(directory)
        directory_path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(
            self.index,
            str(directory_path / "faiss.index"),
        )

        # Save corresponding chunk metadata
        with open(
            directory_path / "chunks.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(self.chunks, file, indent=4)

    def load(self, directory: str = "vector_db"):
        """Load the FAISS index and chunk metadata from disk."""

        directory_path = Path(directory)

        index_path = directory_path / "faiss.index"
        chunks_path = directory_path / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                "Saved FAISS index or chunk metadata not found."
            )

        # Restore FAISS index
        loaded_index = faiss.read_index(str(index_path))

        if loaded_index.d != self.dimension:
            raise ValueError("Saved index dimension mismatch")

        # Restore chunk metadata
        with open(chunks_path, "r", encoding="utf-8") as file:
            loaded_chunks = json.load(file)

        if loaded_index.ntotal != len(loaded_chunks):
            raise ValueError("Index and chunk metadata count mismatch")

        self.index = loaded_index
        self.chunks = loaded_chunks
