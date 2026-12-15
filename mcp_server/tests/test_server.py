"""MCP server tests: call the tools directly on a temporary database."""
import pytest

import server


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DB", tmp_path / "study.json")

def test_notes_are_saved_and_searchable():
    server.save_note("RAG", "chunk -> embed -> retrieve -> answer")
    assert server.search_notes("embed")[0]["title"] == "RAG"
    assert server.search_notes("whisper") == []

def test_quiz_uses_flashcards_of_the_topic():
    assert "error" in server.quiz_me("RAG")   # no cards yet -> helpful error
    server.add_flashcard("RAG", "What does the R stand for?", "Retrieval")
    assert server.quiz_me("rag")["answer"] == "Retrieval"
    assert "Flashcards: 1 (RAG: 1)" in server.progress()
