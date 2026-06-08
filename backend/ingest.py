import glob
import json
import logging
import warnings
from pathlib import Path
from typing import Set, Tuple, List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import FAISS
from config import settings

# Suppress LangChain deprecation warning for PyPDFLoader
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain_community")



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

INGESTED_FILES_RECORD = Path("data", "ingested.json")

def get_ingested_files() -> Set[str]:
    """Returns a set of already ingested file paths."""
    if INGESTED_FILES_RECORD.exists():
        with open(INGESTED_FILES_RECORD, "r") as f:
            return set(json.load(f))
    return set()

def save_ingested_files(ingested_files: Set[str]) -> None:
    """Saves the set of ingested file paths."""
    with open(INGESTED_FILES_RECORD, "w") as f:
        json.dump(list(ingested_files), f)

def load_new_documents(data_dir: str, ingested_files: Set[str]) -> Tuple[List[Document], List[str]]:
    """Loads PDF documents from the given directory that haven't been ingested yet."""
    pdf_files = glob.glob(str(Path(data_dir) / "*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDFs found in {data_dir}. Please add some 10-K filings.")
        return [], []
    
    docs = []
    new_files = []
    for file in pdf_files:
        # Standardize path for tracking
        file_path = str(Path(file).resolve())
        if file_path in ingested_files:
            logger.info(f"Skipping already ingested file: {file}")
            continue
            
        logger.info(f"Loading {file}...")
        loader = PyPDFLoader(file)
        docs.extend(loader.load())
        new_files.append(file_path)
        
    return docs, new_files

def update_faiss_index(data_dir: str = "data", index_path: str = "faiss_index") -> None:
    """Ingests new PDFs, chunks them, embeds and updates/saves to FAISS."""
    if not settings.HUGGINGFACEHUB_API_TOKEN:
        logger.warning("HUGGINGFACEHUB_API_TOKEN is not set in environment or .env file.")
        return

    ingested_files = get_ingested_files()
    docs, new_files = load_new_documents(data_dir, ingested_files)
    
    if not docs:
        logger.info("No new documents to ingest.")
        return
        
    logger.info(f"Loaded {len(docs)} new pages. Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    splits = text_splitter.split_documents(docs)
    logger.info(f"Created {len(splits)} chunks. Generating embeddings...")

    # Using HuggingFaceEndpointEmbeddings as per user request
    embeddings = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        task="feature-extraction",
        huggingfacehub_api_token=settings.HUGGINGFACEHUB_API_TOKEN
    )

    index_dir = Path(index_path)
    if index_dir.exists() and (index_dir / "index.faiss").exists():
        logger.info("Loading existing FAISS index...")
        vectorstore = FAISS.load_local(
            index_path, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        logger.info("Adding new documents to existing index...")
        vectorstore.add_documents(documents=splits)
    else:
        logger.info("Building new FAISS index...")
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    
    vectorstore.save_local(index_path)
    
    # Update ingested files record
    ingested_files.update(new_files)
    save_ingested_files(ingested_files)
    
    logger.info(f"FAISS index saved successfully to '{index_path}'.")

if __name__ == "__main__":
    update_faiss_index()
