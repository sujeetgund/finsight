# FinSight

FinSight is a production-ready, highly-accurate RAG (Retrieval-Augmented Generation) application built specifically for querying and analyzing complex financial documents, particularly 10-K filings.

## Key Features

- **Design System**: Features a sleek, modern UI with a pure black background, zero border-radius elements, and distinct typography following strict design constraints.
- **Robust Fact-Checking Guard**: Implements a strict hallucination guard using LangChain's Structured Outputs and a specialized cross-check model (`openai/gpt-oss-20b`). Answers that cannot be grounded in the provided context trigger a high-visibility warning in the UI.
- **Incremental Ingestion Pipeline**: Efficiently processes massive 10-K PDFs via `FAISS` and tracks ingested files via a local manifest (`ingested.json`) to prevent redundant work.
- **Real-Time Source Citations & Confidence**: Returns specific source document names, page numbers, and raw L2 FAISS distance scores to provide transparency into the RAG retrieval quality.
- **Production-Ready Architecture**: Built using FastAPI with Dependency Injection (`Depends`) and proper application lifespans, tested heavily via `pytest`.

## Architecture Overview

1. **Frontend (Next.js 16, React 19, Tailwind CSS)**
2. **Backend (FastAPI, Python 3.12, LangChain)**
   - Exposes `/api/chat` to handle queries.
   - Utilizes `FAISS` for vector storage and `HuggingFaceEndpointEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`) for embeddings.
   - Primary LLM: `llama-3.1-8b-instant` (via Groq).
   - Guard LLM: `openai/gpt-oss-20b` (via Groq/Custom Endpoint).

## Getting Started

### Prerequisites

- [uv](https://github.com/astral-sh/uv) (for backend package management)
- Node.js & pnpm (for frontend)
- API Keys: `GROQ_API_KEY`, `HUGGINGFACEHUB_API_TOKEN`

### Backend Setup

```bash
cd backend
# Create the environment and install dependencies
uv sync

# Set environment variables (create a .env file)
echo "GROQ_API_KEY=your_key_here" > .env
echo "HUGGINGFACEHUB_API_TOKEN=your_token_here" >> .env

# Run tests
uv run pytest

# Ingest your PDFs (place your 10-K PDFs in the backend/data/ directory)
uv run python ingest.py

# Start the server
uv run uvicorn main:app --reload
```

### Frontend Setup

```bash
cd frontend

# Install dependencies
pnpm install

# Create local env file
echo "NEXT_PUBLIC_API_URL=http://127.0.0.1:8000" > .env.local

# Run the development server
pnpm dev
```

## Running the Tests

The backend test suite covers the incremental ingestion pipeline, document formatting, and the hallucination guard using mocked LLMs. To run:

```bash
cd backend
uv run pytest
```

## Future Work
- Implement BM25 or Cohere Rerank for Hybrid Search.
- Add advanced conversational memory (e.g., sliding window context).
- Cloud deployment (Vercel for frontend, Render/Railway for backend).
