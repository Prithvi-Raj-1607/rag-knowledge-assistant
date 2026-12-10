# Intelligent Document Q&A — RAG-Based AI Knowledge Assistant

An AI-powered document question-answering system that uses Retrieval-Augmented Generation (RAG) to answer questions from uploaded documents.

The system extracts information from PDF, TXT, and DOCX files, converts document chunks into embeddings, retrieves relevant information using FAISS, and generates context-grounded answers using a locally running LLM through Ollama.

## Features

- Supports PDF, TXT, and DOCX document ingestion.
- Extracts and processes document text.
- Splits documents into overlapping text chunks.
- Generates semantic embeddings using Sentence Transformers.
- Performs similarity search using FAISS.
- Generates grounded answers using a local LLM.
- Provides source references for retrieved information.
- Supports conversational follow-up questions.
- Stores conversation history in PostgreSQL.
- Exposes functionality through a FastAPI backend.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Document Processing | PyMuPDF, python-docx |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Large Language Model | Ollama (Llama 3.2 3B) |
| Backend | FastAPI |
| Database | PostgreSQL |
| Planned Frontend | Streamlit |
| Data Processing | NumPy, Pandas |

## Architecture

1. Document Upload
2. Text Extraction
3. Text Chunking
4. Embedding Generation
5. Vector Storage using FAISS
6. Semantic Retrieval
7. Context Construction
8. Answer Generation using Ollama
9. Source References
10. Conversation History using PostgreSQL

## Project Structure

```text
rag-knowledge-assistant/
├── data/
│   ├── uploads/
│   └── processed/
├── docs/
├── evaluation/
├── frontend/
├── src/
│   ├── api/
│   ├── database/
│   ├── document_processing/
│   ├── embeddings/
│   ├── generation/
│   ├── retrieval/
│   └── vector_store/
├── tests/
├── vector_db/
├── requirements.txt
├── .env.example
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd rag-knowledge-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Update the `DATABASE_URL` in `.env` with your PostgreSQL connection details.

### 5. Start Ollama

Install Ollama and download the model:

```bash
ollama pull llama3.2:3b
```

Ensure the Ollama service is running.

### 6. Initialize the database

Create the PostgreSQL database `rag_knowledge_assistant`, then run:

```bash
python -c "from src.database.schema import create_tables; create_tables()"
```

## Running the API

Start the FastAPI server:

```bash
uvicorn src.api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## Testing

Run individual tests using:

```bash
python -m tests.test_loader
python -m tests.test_chunker
python -m tests.test_embedder
python -m tests.test_retriever
python -m tests.test_rag_pipeline
python -m tests.test_rag_integration

## Current Development Status

- Document ingestion and extraction implemented.
- Text chunking implemented.
- Embedding generation implemented.
- FAISS indexing and semantic retrieval implemented.
- Local LLM integration implemented.
- RAG question-answering pipeline implemented.
- FastAPI endpoints implemented.
- PostgreSQL conversation persistence implemented.
- Automated tests created.

## Future Improvements

- Streamlit user interface.
- Improved retrieval and ranking.
- RAG evaluation using appropriate evaluation metrics.
- Document upload validation and file-size limits.
- Improved error handling and logging.
- Deployment and production readiness.

## Disclaimer

This project is intended for educational and portfolio purposes. Generated answers depend on the quality and relevance of the uploaded documents and retrieved context.
