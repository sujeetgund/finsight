import pytest
import sys
import os
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import functions to test
from ingest import get_ingested_files, save_ingested_files, INGESTED_FILES_RECORD
from main import format_docs
from guard import check_hallucination

@pytest.fixture
def mock_ingested_file(tmp_path):
    # Override INGESTED_FILES_RECORD for tests
    import ingest
    original_path = ingest.INGESTED_FILES_RECORD
    test_path = tmp_path / "test_ingested.json"
    ingest.INGESTED_FILES_RECORD = test_path
    yield test_path
    # Restore original
    ingest.INGESTED_FILES_RECORD = original_path

def test_ingested_files_workflow(mock_ingested_file):
    # Initially should be empty
    assert get_ingested_files() == set()
    
    # Save some files
    files_to_save = {"/test/path/1.pdf", "/test/path/2.pdf"}
    save_ingested_files(files_to_save)
    
    # Should read them back correctly
    loaded_files = get_ingested_files()
    assert loaded_files == files_to_save

def test_format_docs():
    class MockDoc:
        def __init__(self, page_content, metadata):
            self.page_content = page_content
            self.metadata = metadata
            
    docs = [
        MockDoc("Apple reported $100B revenue.", {"source": "apple_10k.pdf", "page": 0}),
        MockDoc("Microsoft had $120B revenue.", {"source": "msft_10k.pdf", "page": 1})
    ]
    
    formatted = format_docs(docs)
    assert "Document: apple_10k.pdf (Page 0)" in formatted
    assert "Content: Apple reported $100B revenue." in formatted
    assert "Document: msft_10k.pdf (Page 1)" in formatted

def test_check_hallucination_grounded(monkeypatch):
    from guard import check_hallucination, GroundedCheck
    from langchain_core.runnables import RunnableLambda
    
    class FakeLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda x: GroundedCheck(is_grounded=True))

    # Mock ChatGroq initialization
    monkeypatch.setattr("langchain_groq.ChatGroq", lambda **kwargs: FakeLLM())
    
    result = check_hallucination("Context", "Answer")
    assert result is True

def test_check_hallucination_not_grounded(monkeypatch):
    from guard import check_hallucination, GroundedCheck
    from langchain_core.runnables import RunnableLambda
    
    class FakeLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda x: GroundedCheck(is_grounded=False))

    # Mock ChatGroq initialization
    monkeypatch.setattr("langchain_groq.ChatGroq", lambda **kwargs: FakeLLM())
            
    result = check_hallucination("Context", "Answer")
    assert result is False
