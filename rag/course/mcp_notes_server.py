"""
Session 8 · DotPy LLM Track
Minimal MCP server exposing a note-taking API.

    pip install mcp

Run standalone with:
    python mcp_notes_server.py           # exposes stdio server
Connect from Claude Desktop by adding to config:
    { "mcpServers": { "notes": { "command": "python", "args": ["mcp_notes_server.py"] } } }
"""
import json
import os
import time
import uuid

from mcp.server.fastmcp import FastMCP

DB = "notes.json"
def _load():
    if not os.path.exists(DB): return {}
    with open(DB) as f: return json.load(f)
def _save(d):
    with open(DB, "w") as f: json.dump(d, f, indent=2)

mcp = FastMCP("DotPy Notes")

@mcp.tool()
def add_note(title: str, body: str) -> str:
    """Create a new note and return its id."""
    notes = _load()
    nid = uuid.uuid4().hex[:8]
    notes[nid] = {"title": title, "body": body, "ts": time.time()}
    _save(notes)
    return nid

@mcp.tool()
def list_notes() -> list[dict]:
    """List all notes (id + title)."""
    return [{"id": k, "title": v["title"]} for k, v in _load().items()]

@mcp.tool()
def search_notes(query: str) -> list[dict]:
    """Substring search over title and body."""
    q = query.lower()
    return [{"id": k, "title": v["title"]}
            for k, v in _load().items()
            if q in v["title"].lower() or q in v["body"].lower()]

@mcp.resource("notes://{note_id}")
def get_note(note_id: str) -> str:
    """Return the full body of a note by id."""
    n = _load().get(note_id)
    return n["body"] if n else "Not found."

@mcp.prompt()
def summarize_note(note_id: str) -> str:
    """Prompt template: summarize a note in 3 bullets."""
    return f"Read notes://{note_id} and summarize it in exactly 3 bullets."

if __name__ == "__main__":
    mcp.run()
