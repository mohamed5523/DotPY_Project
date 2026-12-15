"""
Backend API (FastAPI): the agent + voice. The ONLY service that holds the Groq key.
The frontend talks only to this service; this service talks to the RAG and MCP services.

    POST   /chat        {"question", "thread_id"} -> streamed lines {"type": "tool" | "text" | "error", "value"}
    POST   /transcribe  audio file                -> {"text"}
    POST   /speak       {"text"}                  -> WAV audio
    GET / POST / DELETE  /files                   -> forwarded to the RAG service

    uvicorn main:app --port 8000
"""
import json
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

import voice
from agent import TOOLS, astream_answer, build_agent, load_mcp_tools
from config import RAG_URL

agent = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    agent = build_agent(TOOLS + await load_mcp_tools())   # local tools + the MCP server's tools
    yield

app = FastAPI(title="DotPy Study Buddy backend", lifespan=lifespan)

@app.exception_handler(Exception)
async def show_error(request, e: Exception):
    """Any error (e.g. a Groq rate limit) goes back as a readable message the UI can show."""
    return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, status_code=500)


class Question(BaseModel):
    question: str
    thread_id: str   # one memory thread per browser tab

class Speech(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat")
async def chat(q: Question):
    async def events():
        try:
            async for kind, value in astream_answer(agent, q.question, q.thread_id):
                yield json.dumps({"type": kind, "value": value}) + "\n"
        except Exception as e:   # the stream already started: send the error as the last event
            yield json.dumps({"type": "error", "value": f"{type(e).__name__}: {e}"}) + "\n"
    return StreamingResponse(events(), media_type="application/x-ndjson")

@app.post("/transcribe")
def transcribe(audio: UploadFile):
    return {"text": voice.transcribe(audio.file.read())}

@app.post("/speak")
def speak(body: Speech):
    return Response(voice.speak(body.text), media_type="audio/wav")


# ---- The student's files: forwarded to the RAG service (the frontend never calls it directly)
@app.get("/files")
def list_files():
    return httpx.get(f"{RAG_URL}/files").json()

@app.post("/files")
def add_file(file: UploadFile):
    response = httpx.post(f"{RAG_URL}/files", files={"file": (file.filename, file.file.read())}, timeout=None)
    if response.is_error:
        raise HTTPException(response.status_code, response.json()["detail"])
    return response.json()

@app.delete("/files")
def remove_file(name: str):
    return httpx.delete(f"{RAG_URL}/files", params={"name": name}).json()
