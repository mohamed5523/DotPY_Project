"""Tests for backend/config.py: the settings of the backend (plain Python, no libraries needed)."""

import config


def test_agent_limits_are_positive_numbers():
    # The agent stops calling tools after MAX_TOOL_ROUNDS, and remembers MAX_HISTORY messages
    assert config.MAX_TOOL_ROUNDS > 0
    assert config.MAX_HISTORY > 0


def test_there_is_a_voice_for_arabic_and_english():
    assert set(config.TTS_VOICES) == {"ar", "en"}


def test_service_urls_are_web_addresses():
    assert config.RAG_URL.startswith("http")
    assert config.MCP_URL.startswith("http")
