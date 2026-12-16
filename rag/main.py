"""
RAG service (FastAPI): the only service that touches Chroma and the embedding models.

    GET    /search?query=...&collection=course|my_files   -> {"context": passages with [source p.N] labels}
    GET    /files                                          -> {file name: chunks}
    POST   /files   (upload)                               -> {"chunks": N}
    DELETE /files?name=...
    
#new comment 
    uvicorn main:app --port 8001
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal


from fastapi import FastAPI, HTTPException, UploadFile

import rag



@asynccontextmanager
async def lifespan(app: FastAPI):
    rag.index_course()   # first start: download the embedding model and index course/
    yield

app = FastAPI(title="DotPy RAG service", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/search")
def search(query: str, collection: Literal["course", "my_files"] = "course"):
    return {"context": rag.search(query, collection)}

@app.get("/files")
def list_files():
    return rag.list_files()

@app.post("/files")
def add_file(file: UploadFile):
    try:
        return {"chunks": rag.add_file(Path(file.filename).name, file.file.read())}
    except Exception as e:   # unsupported, corrupt or password-protected file
        raise HTTPException(400, f"Could not read {file.filename}: {e}")

@app.delete("/files")
def remove_file(name: str):
    rag.remove_file(name)
    return {"removed": name}
