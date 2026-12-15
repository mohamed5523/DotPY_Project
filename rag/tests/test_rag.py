"""RAG tests: course corpus, loaders, citations and the student's files (fake embeddings: no download)."""
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import rag


def test_course_has_at_least_20_documents():
    assert len([p for p in rag.COURSE_DIR.iterdir() if p.suffix in rag.LOADERS]) >= 20

def test_pptx_slides_are_contextual_chunks():
    path = rag.COURSE_DIR / "Session_08_Presentation.pptx"
    slides = rag.load_pptx(path.name, path.read_bytes())
    tools_slide = next(s for s in slides if s.metadata["page"] == 8)                 # slide 9: "Tools"
    assert tools_slide.page_content.startswith("SESSION 08 · Model Context Protocol\nTools")
    assert "Agents Track" not in tools_slide.page_content                          # repeated header removed
    assert all(s.metadata["page"] != 7 for s in slides)                              # divider "PART 2" skipped

def test_citation_labels():
    slide = Document("...", metadata={"source": "Session_02_Presentation.pptx", "page": 8})
    code = Document("...", metadata={"source": "attention_from_scratch.py"})
    assert rag.cite(slide) == "Session_02_Presentation.pptx p.9"                  # pages are 0-based inside
    assert rag.cite(code) == "attention_from_scratch.py"

def test_uploaded_files_are_indexed_replaced_and_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "CHROMA_DIR", str(tmp_path))
    monkeypatch.setattr(rag, "embeddings", lambda collection: DeterministicFakeEmbedding(size=32))
    rag.get_store.cache_clear()

    assert rag.add_file("rules.md", "The graduation project is due on 15 December.".encode()) == 1
    assert rag.list_files() == {"rules.md": 1}
    assert rag.search("deadline", rag.FILES).startswith("[rules.md]\n")

    rag.add_file("rules.md", b"New version of the rules.")          # same name -> replaced, not duplicated
    assert rag.list_files() == {"rules.md": 1}

    rag.remove_file("rules.md")
    assert rag.list_files() == {}
    assert rag.add_file("empty.txt", b"") == 0                      # no text (like a scanned PDF): nothing kept
    rag.get_store.cache_clear()

def test_each_collection_has_its_own_embedding_model():
    course, files = rag.embeddings(rag.COURSE), rag.embeddings(rag.FILES)
    assert course.model_name == "BAAI/bge-small-en-v1.5"              # English BGE for the course
    assert files.model_name.startswith("Qwen/Qwen3-Embedding")        # multilingual Qwen3 for the student's files
    assert "model" not in vars(files)                                 # nothing loaded until first use
