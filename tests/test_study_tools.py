"""Tests for mcp_server/server.py: the study tools (notes, flashcards, quiz).

We call the tool functions directly, like normal Python functions.
"""

import pytest

# Skip this file if the `mcp` library is not installed
server = pytest.importorskip("server")


@pytest.fixture(autouse=True)
def empty_database(tmp_path, monkeypatch):
    """Before each test: point the tools to a new empty file, so tests never touch real data."""
    monkeypatch.setattr(server, "DB", tmp_path / "study.json")


def test_save_note_counts_the_notes():
    assert "1 notes" in server.save_note("RAG", "chunk, embed, retrieve")
    assert "2 notes" in server.save_note("LSTM", "has 3 gates")


def test_search_notes_ignores_upper_and_lower_case():
    server.save_note("RAG", "Retrieval Augmented Generation")
    # Found, even with a small "r"
    assert len(server.search_notes("retrieval")) == 1
    # A word that is in no note gives an empty list
    assert server.search_notes("whisper") == []


def test_quiz_without_flashcards_returns_an_error():
    assert "error" in server.quiz_me("RAG")


def test_quiz_returns_a_saved_flashcard():
    server.add_flashcard("RAG", "What does R stand for?", "Retrieval")
    card = server.quiz_me("rag")
    assert card["answer"] == "Retrieval"


def test_progress_shows_flashcards_per_topic():
    server.add_flashcard("RAG", "Q1", "A1")
    server.add_flashcard("RAG", "Q2", "A2")
    assert "Flashcards: 2 (RAG: 2)" in server.progress()
