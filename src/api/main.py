from src.generation.rag_pipeline import RAGPipeline
from pydantic import BaseModel
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from src.embeddings.indexing_service import DocumentIndexingService
from uuid import uuid4
from src.database.conversation_repository import ConversationRepository
from src.embeddings.embedder import EmbeddingModel

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3
    conversation_id: str | None = None


app = FastAPI(
    title="Intelligent Document Q&A",
    description="A RAG-based AI Knowledge Assistant API",
    version="1.0.0",
)

UPLOAD_DIRECTORY = Path("data/uploads")

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}

# Initialize one shared embedding model
shared_embedder = EmbeddingModel()

# Initialize document indexing service
indexing_service = DocumentIndexingService(
    vector_db_directory="vector_db",
    embedder=shared_embedder,
)

# Initialize RAG pipeline using the same model
rag_pipeline = RAGPipeline(
    vector_store=indexing_service.vector_store,
    embedder=shared_embedder,
)

conversation_repository = ConversationRepository()

@app.get("/")
def home():
    return {
        "message": "Welcome to Intelligent Document Q&A API",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "RAG Knowledge Assistant",
    }



@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload PDF, TXT or DOCX.",
        )

    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)

    file_path = UPLOAD_DIRECTORY / Path(file.filename).name

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        file_path.write_bytes(content)

    finally:
        await file.close()

    # Automatically index the uploaded document
    try:
        indexing_result = indexing_service.index_document(
            str(file_path)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document indexing failed: {str(error)}",
        )

    return {
        "message": "Document uploaded and processed.",
        "filename": file_path.name,
        "file_type": extension,
        "upload_status": "success",
        "indexing_result": indexing_result,
    }

@app.get("/documents")
def list_documents():
    chunks = indexing_service.vector_store.chunks

    documents = {}

    for chunk in chunks:
        metadata = chunk["metadata"]
        filename = metadata["source"]

        if filename not in documents:
            documents[filename] = {
                "filename": filename,
                "file_type": metadata["file_type"],
                "total_chunks": 0,
            }

        documents[filename]["total_chunks"] += 1

    return {
        "total_documents": len(documents),
        "documents": list(documents.values()),
    }



@app.post("/ask")
def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    if request.top_k <= 0 or request.top_k > 10:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 10.",
        )

    conversation_id = (
        request.conversation_id
        or str(uuid4())
    ).strip()

    if not conversation_id:
        raise HTTPException(
            status_code=400,
            detail="Conversation ID cannot be empty.",
        )

    try:
        # Create the conversation if it does not exist
        conversation_repository.create_conversation(
            conversation_id
        )

        # Retrieve existing conversation history from PostgreSQL
        history = conversation_repository.get_history(
            conversation_id
        )

        # Generate an answer using previous messages
        result = rag_pipeline.ask(
            question=request.question,
            top_k=request.top_k,
            conversation_history=history,
        )

        # Save the new user message and assistant response
        new_messages = [
            {
                "role": "user",
                "content": request.question,
            },
            {
                "role": "assistant",
                "content": result["answer"],
            },
        ]

        conversation_repository.save_messages(
            conversation_id,
            new_messages,
        )

        return {
            "status": "success",
            "conversation_id": conversation_id,
            "result": result,
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Question answering failed: {str(error)}",
        )


@app.get("/conversations/{conversation_id}")
def get_conversation_history(conversation_id: str):
    """Retrieve messages from a conversation stored in PostgreSQL."""

    if not conversation_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Conversation ID cannot be empty.",
        )

    try:
        # Check whether the conversation exists
        exists = conversation_repository.conversation_exists(
            conversation_id
        )

        if not exists:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found.",
            )

        # Retrieve conversation history from PostgreSQL
        history = conversation_repository.get_history(
            conversation_id
        )

        return {
            "status": "success",
            "conversation_id": conversation_id,
            "total_messages": len(history),
            "history": history,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve conversation: {str(error)}",
        )
