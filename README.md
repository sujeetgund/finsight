# FinSight

A RAG system for querying SEC 10-K filings. Ask questions about a company's 
financials, risks, or operations — get cited, grounded answers with a 
confidence score and a hallucination warning when the context can't support 
the claim.

## Features

- **Hybrid search** — fuses semantic (vector) and keyword (TSV) retrieval 
  using Reciprocal Rank Fusion (RRF) for higher recall on financial terminology
- **Hallucination guard** — flags answers not grounded in retrieved context 
  using LangChain structured outputs; shown as a high-visibility warning in the UI
- **Source citations + confidence score** — every answer includes document 
  name, page number, and a 0–100% confidence score derived from RRF ranking
- **Streaming responses** — real-time token streaming via SSE; citations and 
  guard results render progressively without waiting for full generation
- **CI pipeline** — automated test suite covering ingestion, document 
  formatting, and the hallucination guard; runs on every push via GitHub Actions

## Stack

**Backend:** FastAPI, LangChain, PostgreSQL + pgvector, `langchain-postgres` 
(PGVectorStore with TSV keyword indexing), HuggingFace embeddings 
(`all-MiniLM-L6-v2`), Llama 3.1 8B via Groq, Python 3.12, uv

**Frontend:** Next.js, React, Tailwind CSS

## Getting Started

### Prerequisites
- [uv](https://github.com/astral-sh/uv)
- Node.js + pnpm
- PostgreSQL with `pgvector` extension
- API keys: `GROQ_API_KEY`, `HUGGINGFACEHUB_API_TOKEN`, `DATABASE_URL`

### Backend

```bash
cd backend
uv sync

# Configure environment
cp .env.example .env  # then fill in your keys

# Ingest PDFs — place 10-K files in backend/data/ first
uv run ingest.py

uv run main.py
```

### Frontend

```bash
cd frontend
pnpm install
echo "NEXT_PUBLIC_API_URL=http://127.0.0.1:8000" > .env.local
pnpm dev
```

### Tests

```bash
cd backend
uv run pytest tests/ -v
```