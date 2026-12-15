"""Backend settings. GROQ_API_KEY (and the optional LANGSMITH_* keys) come from the environment (.env)."""
import os

# Groq models (LLM + speech)
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
ASR_MODEL = "whisper-large-v3-turbo"
TTS_VOICES = {  # language -> (model, voice)
    "en": ("canopylabs/orpheus-v1-english", "diana"),
    "ar": ("canopylabs/orpheus-arabic-saudi", "noura"),
}

# The other services (Docker sets these to the container names)
RAG_URL = os.getenv("RAG_URL", "http://localhost:8001")
MCP_URL = os.getenv("MCP_URL", "http://localhost:8002/mcp")

# Agent limits
MAX_TOOL_ROUNDS = 5   # loop cap: after 5 rounds of tool calls the agent must answer
MAX_HISTORY = 8       # older chat messages sent to the LLM (keeps tokens low)
