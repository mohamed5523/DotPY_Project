"""Tests for rag/rag.py: citation labels and splitting text into chunks.

These helpers need no embedding model and no database.
"""

import pytest

# Skip this file if the RAG libraries are not installed
rag = pytest.importorskip("rag")

# The LangChain "Document" class that rag.py already imports
Document = rag.Document


def test_slide_citation_shows_the_page_number_starting_from_1():
    # Inside the code pages are counted from 0, but people count from 1
    slide = Document("...", metadata={"source": "Session_02.pptx", "page": 0})
    assert rag.cite(slide) == "Session_02.pptx p.1"


def test_file_without_pages_is_cited_by_its_name():
    code = Document("...", metadata={"source": "attention_from_scratch.py"})
    assert rag.cite(code) == "attention_from_scratch.py"


def test_long_text_is_split_into_small_chunks():
    # About 4,300 characters, as bytes (like an uploaded file)
    long_text = ("RAG finds the answer in the course files. " * 100).encode()
    chunks = rag.load_chunks("notes.txt", long_text)
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 800 for chunk in chunks)
    assert all(chunk.metadata["source"] == "notes.txt" for chunk in chunks)
