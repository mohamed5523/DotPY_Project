"""
RAG: load -> chunk -> embed -> store in Chroma -> search with citations.
One Chroma database, two collections:
    "course"   : the course material in course/ (indexed automatically on the first start)
    "my_files" : the files the student uploads from the UI
"""
import io
import os
from collections import Counter
from functools import cached_property, lru_cache
from pathlib import Path

import docx
from fastembed import TextEmbedding
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation
from pypdf import PdfReader

COURSE_DIR = Path(__file__).parent / "course"
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COURSE, FILES = "course", "my_files"

# Groq has no embeddings API, so we embed locally on the CPU (FastEmbed), one model per collection:
# collection -> (model, the instruction the model expects in front of every query)
EMBEDDINGS = {
    COURSE: ("BAAI/bge-small-en-v1.5",          # the English course: small (67 MB) and fast
             "Represent this sentence for searching relevant passages: "),
    FILES: ("Qwen/Qwen3-Embedding-0.6B-Q",      # the student's files, any language (Arabic too): ~1.1 GB
            "Instruct: Given a question, retrieve passages that answer it\nQuery:"),
}


# ------------------------------------------------------------------
# 1. Load + chunk: one Document per PDF page / slide / file (page is 0-based)
# ------------------------------------------------------------------
def load_pdf(name: str, data: bytes):
    return [Document(page.extract_text(), metadata={"source": name, "page": i})
            for i, page in enumerate(PdfReader(io.BytesIO(data)).pages)]

def slide_text(slide) -> str:
    texts = (shape.text_frame.text.strip() for shape in slide.shapes if shape.has_text_frame)
    return "\n".join(t for t in texts if t and "Agents Track" not in t)   # drop the header repeated on every slide

def load_pptx(name: str, data: bytes):
    """Contextual chunks: every slide starts with its deck title (e.g. "SESSION 08 · Model Context Protocol"),
    so a "Tools" slide still matches questions about MCP. Near-empty divider slides are skipped."""
    slides = [slide_text(slide) for slide in Presentation(io.BytesIO(data)).slides]
    deck = " · ".join(slides[0].split("\n")[:2])
    return [Document(f"{deck}\n{text}", metadata={"source": name, "page": i})
            for i, text in enumerate(slides) if len(text) > 80]

def load_docx(name: str, data: bytes):
    return [Document("\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs), metadata={"source": name})]

def load_text(name: str, data: bytes):
    return [Document(data.decode("utf-8", errors="ignore"), metadata={"source": name})]

LOADERS = {".pdf": load_pdf, ".pptx": load_pptx, ".docx": load_docx,
           ".py": load_text, ".md": load_text, ".txt": load_text}

def load_chunks(name: str, data: bytes) -> list[Document]:
    """Any supported file -> chunks of ~800 characters (100 overlap)."""
    docs = LOADERS[Path(name).suffix.lower()](name, data)
    return RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)


# ------------------------------------------------------------------
# 2. Embeddings + vector store
# ------------------------------------------------------------------
class LocalEmbeddings(Embeddings):
    """A local FastEmbed model behind LangChain's interface. Queries get the instruction the model was trained with."""
    def __init__(self, model_name: str, query_prefix: str):
        self.model_name, self.query_prefix = model_name, query_prefix

    @cached_property
    def model(self):
        return TextEmbedding(self.model_name)   # downloaded/loaded on first use only (Qwen3 is ~1.1 GB)

    def embed_documents(self, texts):
        # small batches keep memory low (the default 256 long chunks needs ~3 GB and gets the container killed)
        return [vector.tolist() for vector in self.model.embed(texts, batch_size=16)]

    def embed_query(self, text):
        return self.embed_documents([self.query_prefix + text])[0]

def embeddings(collection: str) -> Embeddings:
    return LocalEmbeddings(*EMBEDDINGS[collection])

@lru_cache
def get_store(collection: str) -> Chroma:
    return Chroma(collection, embeddings(collection), persist_directory=CHROMA_DIR)

def index_course():
    """First start only: index every file in course/ (27 files -> 240 chunks)."""
    store = get_store(COURSE)
    if not store.get(limit=1)["ids"]:
        chunks = [chunk for path in sorted(COURSE_DIR.iterdir()) if path.suffix in LOADERS
                  for chunk in load_chunks(path.name, path.read_bytes())]
        store.add_documents(chunks)
        print(f"Indexed the course: {len(chunks)} chunks")


# ------------------------------------------------------------------
# 3. The student's files: add / list / remove
# ------------------------------------------------------------------
def add_file(name: str, data: bytes) -> int:
    """Index an uploaded file into "my_files" (an older file with the same name is replaced).
    Returns the number of chunks: 0 means no text (e.g. a scanned PDF), so nothing is stored."""
    chunks = load_chunks(name, data)
    remove_file(name)
    if chunks:
        get_store(FILES).add_documents(chunks)
    return len(chunks)

def list_files() -> dict[str, int]:
    """{file name: number of chunks} for every uploaded file."""
    return dict(Counter(m["source"] for m in get_store(FILES).get(include=["metadatas"])["metadatas"]))

def remove_file(name: str):
    store = get_store(FILES)
    if ids := store.get(where={"source": name})["ids"]:
        store.delete(ids)


# ------------------------------------------------------------------
# 4. Search: the top-k chunks, each labelled with its source for citations
# ------------------------------------------------------------------
def cite(doc: Document) -> str:
    page = doc.metadata.get("page")
    return doc.metadata["source"] + (f" p.{page + 1}" if page is not None else "")

def search(query: str, collection: str = COURSE, k: int = 6) -> str:
    hits = get_store(collection).similarity_search(query, k=k)
    return "\n\n".join(f"[{cite(doc)}]\n{doc.page_content}" for doc in hits)
