"""
DotPy Study Tools: our own MCP server (FastMCP, streamable HTTP on port 8002).
    Tools    : save_note, search_notes, add_flashcard, quiz_me
    Resource : study://progress
    Prompt   : exam_prep

    python server.py      # -> http://localhost:8002/mcp
"""
import json
import os
import random
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DB = Path(os.getenv("STUDY_DATA", "study_data.json"))   # notes + flashcards (a volume in Docker)
mcp = FastMCP("DotPy Study Tools", host="0.0.0.0", port=8002, log_level="WARNING")


def load() -> dict:
    return json.loads(DB.read_text(encoding="utf-8")) if DB.exists() else {"notes": [], "flashcards": []}

def save(data: dict):
    DB.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


@mcp.tool()
def save_note(title: str, body: str) -> str:
    """Save a study note for the student."""
    data = load()
    data["notes"].append({"title": title, "body": body, "date": datetime.now().strftime("%Y-%m-%d %H:%M")})
    save(data)
    return f"Saved note '{title}'. The student now has {len(data['notes'])} notes."

@mcp.tool()
def search_notes(query: str = "") -> list[dict]:
    """Find the student's notes that contain `query` (all notes when empty)."""
    return [n for n in load()["notes"] if query.lower() in (n["title"] + " " + n["body"]).lower()]

@mcp.tool()
def add_flashcard(topic: str, question: str, answer: str) -> str:
    """Add a question/answer flashcard under a topic, e.g. 'RAG' or 'Transformers'."""
    data = load()
    data["flashcards"].append({"topic": topic, "question": question, "answer": answer})
    save(data)
    return f"Flashcard added to '{topic}'."

@mcp.tool()
def quiz_me(topic: str = "") -> dict:
    """Pick a random flashcard (from one topic, or any topic when empty).
    Ask the student the question and keep the answer hidden until they reply."""
    cards = [c for c in load()["flashcards"] if topic.lower() in c["topic"].lower()]
    if not cards:
        return {"error": f"No flashcards for '{topic}' yet. Create some with add_flashcard "
                         "from the course material (use search_course), then call quiz_me again."}
    return random.choice(cards)


@mcp.resource("study://progress")
def progress() -> str:
    """How many notes and flashcards the student has, per topic."""
    data = load()
    topics = sorted({c["topic"] for c in data["flashcards"]})
    per_topic = ", ".join(f"{t}: {sum(c['topic'] == t for c in data['flashcards'])}" for t in topics)
    return f"Notes: {len(data['notes'])} | Flashcards: {len(data['flashcards'])} ({per_topic or 'none'})"

@mcp.prompt()
def exam_prep(topic: str) -> str:
    """A ready-made revision drill for one topic."""
    return (f"Help me revise '{topic}'. Use search_course to review the slides, "
            "make 3 flashcards with add_flashcard, then quiz me one question at a time.")


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
