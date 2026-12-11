from src.vector_store.faiss_store import FAISSVectorStore
from src.retrieval.retriever import Retriever
from src.generation.llm import LLMGenerator
from src.embeddings.embedder import EmbeddingModel

class RAGPipeline:
    """Connect document retrieval and LLM answer generation."""

    def __init__(
        self,
        vector_db_directory: str = "vector_db",
        vector_store: FAISSVectorStore = None,
        embedder: EmbeddingModel = None,
    ):
        # Use the shared embedding model if provided
        self.embedder = embedder or EmbeddingModel()

        # Use the shared vector store if provided
        if vector_store is not None:
            self.vector_store = vector_store
        else:
            self.vector_store = FAISSVectorStore(dimension=384)
            self.vector_store.load(vector_db_directory)

        # Initialize the retriever with the shared embedding model
        self.retriever = Retriever(
            self.vector_store,
            embedder=self.embedder,
        )

        # Initialize the LLM generator
        self.generator = LLMGenerator()


    def ask(
        self,
        question: str,
        top_k: int = 3,
        conversation_history: list[dict] = None,
    ) -> dict:
        """Retrieve relevant chunks and generate an answer."""

        # Rewrite follow-up questions using conversation history
        standalone_question = self.generator.rewrite_question(
            question=question,
            conversation_history=conversation_history,
        )

        # Retrieve relevant document chunks
        retrieved_chunks = self.retriever.retrieve(
            standalone_question,
            top_k=top_k,
        )

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": (
                    "I could not find this information "
                    "in the uploaded documents."
                ),
                "sources": [],
            }

        context_parts = []
        sources = []

        for index, result in enumerate(retrieved_chunks, start=1):
            metadata = result["metadata"]

            source = {
                "id": index,
                "file": metadata["source"],
                "page": metadata["page"],
                "chunk_index": metadata["chunk_index"],
                "semantic_score": round(result["score"], 4),
                "keyword_score": round(result["keyword_score"], 4),
                "hybrid_score": round(result["combined_score"], 4),
            }

            sources.append(source)

            context_parts.append(
                f"[{index}] Source: {metadata['source']}\n"
                f"Page: {metadata['page']}\n"
                f"Content: {result['text']}"
            )

        context = "\n\n".join(context_parts)

        answer = self.generator.generate(
            question=standalone_question,
            context=context,
            conversation_history=conversation_history,
        )

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
        }
