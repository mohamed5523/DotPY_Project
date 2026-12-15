"""
Session 5 · DotPy LLM Track
Minimal PDF RAG with LangChain + Chroma.
    pip install langchain langchain-openai langchain-community langchain-chroma
    pip install pypdf chromadb tiktoken
Set OPENAI_API_KEY. Place any PDF next to this file as ‘doc.pdf’.
"""
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

PDF = "doc.pdf"

# 1. Load
docs = PyPDFLoader(PDF).load()

# 2. Split into chunks with overlap
splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
chunks = splitter.split_documents(docs)
print(f"{len(docs)} pages → {len(chunks)} chunks")

# 3. Embed + store in Chroma (persisted)
emb = OpenAIEmbeddings(model="text-embedding-3-small")
vs  = Chroma.from_documents(chunks, emb, persist_directory="./chroma_db")

# 4. Retriever
retriever = vs.as_retriever(search_kwargs={"k": 3})

# 5. Prompt with a strict instruction to cite
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer the question using ONLY the context below. "
     "If unsure, say ‘I could not find that in the documents.’ "
     "Cite chunk indexes like [1], [2]."),
    ("user", "Context:\n{context}\n\nQuestion: {question}"),
])

def format_docs(docs):
    return "\n\n".join(f"[{i+1}] {d.page_content}" for i, d in enumerate(docs))

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 6. Ask away
q = "Summarize the main topic of this document in 3 bullets."
print("\nAnswer:\n", rag_chain.invoke(q))
