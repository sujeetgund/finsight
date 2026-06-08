import glob
import json
import logging
import warnings
import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from pathlib import Path
from typing import Set, Tuple, List
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from sqlalchemy.ext.asyncio import create_async_engine
from langchain_postgres import PGVector

from config import settings

warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_community")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

INGESTED_FILES_RECORD = Path("data", "ingested.json")

def get_ingested_files() -> Set[str]:
    if INGESTED_FILES_RECORD.exists():
        with open(INGESTED_FILES_RECORD, "r") as f:
            return set(json.load(f))
    return set()

def save_ingested_files(ingested_files: Set[str]) -> None:
    with open(INGESTED_FILES_RECORD, "w") as f:
        json.dump(list(ingested_files), f)

def _load_single_pdf(file_path: str) -> List[Document]:
    logger.info(f"Loading {file_path}...")
    loader = PyPDFLoader(file_path)
    loaded_docs = loader.load()
    for doc in loaded_docs:
        doc.page_content = doc.page_content.replace("\x00", "")
    return loaded_docs

def load_new_documents_concurrently(data_dir: str, ingested_files: Set[str]) -> Tuple[List[Document], List[str]]:
    pdf_files = glob.glob(str(Path(data_dir) / "*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDFs found in {data_dir}.")
        return [], []
    
    new_files = []
    files_to_load = []
    
    for file in pdf_files:
        file_path = str(Path(file).resolve())
        if file_path in ingested_files:
            logger.info(f"Skipping already ingested file: {file}")
            continue
        files_to_load.append(file)
        new_files.append(file_path)
        
    docs = []
    if files_to_load:
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(_load_single_pdf, files_to_load))
            for res in results:
                docs.extend(res)
                
    return docs, new_files

from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig, reciprocal_rank_fusion
from langchain_postgres import PGVectorStore, PGEngine

async def process_and_insert_batch(vectorstore: PGVectorStore, batch: List[Document], batch_idx: int, total_batches: int):
    logger.info(f"Inserting batch {batch_idx}/{total_batches}...")
    await vectorstore.aadd_documents(documents=batch)
    logger.info(f"Batch {batch_idx}/{total_batches} inserted successfully.")

async def update_pgvector_index_async(data_dir: str = "data") -> None:
    if not settings.HUGGINGFACEHUB_API_TOKEN:
        logger.warning("HUGGINGFACEHUB_API_TOKEN is not set.")
        return
        
    if not settings.DATABASE_URL:
        logger.warning("DATABASE_URL is not set.")
        return

    ingested_files = get_ingested_files()
    docs, new_files = load_new_documents_concurrently(data_dir, ingested_files)
    
    if not docs:
        logger.info("No new documents to ingest.")
        return
        
    logger.info(f"Loaded {len(docs)} new pages. Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    # The splitter processes each document individually, so content from different PDFs will NOT be mixed in a single chunk.
    splits = text_splitter.split_documents(docs)
    logger.info(f"Created {len(splits)} chunks. Generating embeddings...")

    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        task="feature-extraction",
        huggingfacehub_api_token=settings.HUGGINGFACEHUB_API_TOKEN
    )

    logger.info("Connecting to Postgres Database (Async)...")
    engine = create_async_engine(settings.DATABASE_URL)
    pg_engine = PGEngine.from_engine(engine)
    
    TABLE_NAME = "finsight_10k_hybrid"
    
    hybrid_search_config = HybridSearchConfig(
        tsv_column="content_tsv",
        tsv_lang="pg_catalog.english",
        fusion_function=reciprocal_rank_fusion,
        fusion_function_parameters={
            "rrf_k": 60,
            "fetch_top_k": 10,
        },
    )
    
    logger.info("Creating hybrid vectorstore tables if they don't exist...")
    await pg_engine.ainit_vectorstore_table(
        table_name=TABLE_NAME,
        vector_size=384,
        id_column="langchain_id",
        content_column="content",
        embedding_column="embedding",
        metadata_json_column="langchain_metadata",
        hybrid_search_config=hybrid_search_config,
        store_metadata=True,
    )
    
    vectorstore = await PGVectorStore.create(
        engine=pg_engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
        id_column="langchain_id",
        content_column="content",
        embedding_column="embedding",
        metadata_json_column="langchain_metadata",
        hybrid_search_config=hybrid_search_config,
    )

    logger.info("Starting concurrent async ingestion into Postgres vector store...")
    batch_size = 200
    batches = [splits[i:i + batch_size] for i in range(0, len(splits), batch_size)]
    
    # Process batches concurrently without throttling
    tasks = [process_and_insert_batch(vectorstore, batch, idx + 1, len(batches)) for idx, batch in enumerate(batches)]
    await asyncio.gather(*tasks)
    
    # Update ingested files record
    ingested_files.update(new_files)
    save_ingested_files(ingested_files)
    
    logger.info("Documents successfully ingested into Postgres.")
    await engine.dispose()

if __name__ == "__main__":
    asyncio.run(update_pgvector_index_async())
