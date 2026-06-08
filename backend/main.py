from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, AsyncGenerator
from pathlib import Path
import logging
import warnings
from contextlib import asynccontextmanager

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from config import settings

# Suppress LangChain deprecation warning for PyPDFLoader
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_community")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from sqlalchemy import create_engine
from langchain_postgres import PGVector

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    # Load resources on startup
    if not settings.DATABASE_URL:
        logger.warning("DATABASE_URL not found. Please set it to connect to Postgres.")
        app.state.vectorstore = None
    else:
        embeddings = HuggingFaceEndpointEmbeddings(
            model="sentence-transformers/all-MiniLM-L6-v2",
            task="feature-extraction",
            huggingfacehub_api_token=settings.HUGGINGFACEHUB_API_TOKEN
        )
        
        logger.info("Connecting to Postgres database for hybrid vectorstore...")
        from sqlalchemy.ext.asyncio import create_async_engine
        async_db_url = settings.DATABASE_URL.replace("postgresql+psycopg://", "postgresql+psycopg://")
        engine = create_async_engine(async_db_url)
        from langchain_postgres import PGEngine, PGVectorStore
        from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion
        
        pg_engine = PGEngine.from_engine(engine)
        
        hybrid_search_config = HybridSearchConfig(
            tsv_column="content_tsv",
            tsv_lang="pg_catalog.english",
            fusion_function=reciprocal_rank_fusion,
            fusion_function_parameters={
                "rrf_k": 60,
                "fetch_top_k": 10,
            },
        )
        
        app.state.vectorstore = await PGVectorStore.create(
            engine=pg_engine,
            table_name="finsight_10k_hybrid",
            embedding_service=embeddings,
            id_column="langchain_id",
            content_column="content",
            embedding_column="embedding",
            metadata_json_column="langchain_metadata",
            hybrid_search_config=hybrid_search_config,
        )
    
    app.state.llm = ChatGroq(
        temperature=0, 
        model_name="llama-3.1-8b-instant", 
        groq_api_key=settings.GROQ_API_KEY
    )
    
    yield
    # Clean up on shutdown if needed

app = FastAPI(title="FinSight API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)

class Citation(BaseModel):
    source: str
    page: int

class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]
    confidence_score: float  # Now represents raw FAISS L2 distance
    is_grounded: bool

def get_vectorstore(request: Request):
    if not request.app.state.vectorstore:
        raise HTTPException(status_code=500, detail="FAISS index not available.")
    return request.app.state.vectorstore

def get_llm(request: Request):
    if not request.app.state.llm:
        raise HTTPException(status_code=500, detail="LLM not initialized.")
    return request.app.state.llm

template = """You are a financial analyst assistant. Answer the user's question based ONLY on the following context retrieved from 10-K filings. 
If you don't know the answer based on the context, say so. Do not invent information.

Context:
{context}

Question: {question}

Answer:"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join([f"Document: {d.metadata.get('source', 'Unknown')} (Page {d.metadata.get('page', 'Unknown')})\nContent: {d.page_content}" for d in docs])

import json
from fastapi.responses import StreamingResponse

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest, req: Request):
    current_vectorstore = get_vectorstore(req)
    current_llm = get_llm(req)
    
    # 1. Retrieve documents using Hybrid Search
    docs_and_scores = await current_vectorstore.asimilarity_search_with_score(request.query, k=4)
    
    docs = [d for d, s in docs_and_scores]
    
    # Calculate confidence score based on RRF max possible score (2/61 = ~0.03278)
    if docs_and_scores:
        top_score = docs_and_scores[0][1]
        max_rrf_score = 2 / 61.0
        confidence = min(100.0, (top_score / max_rrf_score) * 100)
    else:
        confidence = 0.0
    
    # 2. Extract citations
    citations = []
    for doc in docs:
        source = Path(doc.metadata.get("source", "Unknown")).name
        page = doc.metadata.get("page", 0) + 1 
        citations.append(Citation(source=source, page=page))
        
    seen = set()
    unique_citations = []
    for c in citations:
        key = (c.source, c.page)
        if key not in seen:
            seen.add(key)
            unique_citations.append(c)

    async def generate_stream():
        try:
            meta_event = {
                "type": "meta",
                "citations": [c.model_dump() for c in unique_citations],
                "confidence_score": confidence
            }
            yield f"data: {json.dumps(meta_event)}\n\n"
            
            context_str = format_docs(docs)
            chain = prompt | current_llm
            full_answer = ""
            
            async for chunk in chain.astream({"context": context_str, "question": request.query}):
                content = chunk.content
                if content:
                    full_answer += content
                    yield f"data: {json.dumps({'type': 'chunk', 'content': content})}\n\n"
                    
            from guard import check_hallucination
            is_grounded = check_hallucination(context_str, full_answer)
            yield f"data: {json.dumps({'type': 'guard', 'is_grounded': is_grounded})}\n\n"
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'content': 'Internal server error occurred.'})}\n\n"

    return StreamingResponse(generate_stream(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
