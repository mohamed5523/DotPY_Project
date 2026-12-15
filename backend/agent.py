"""
The brain: a LangGraph agent (agent <-> tools loop) with a loop cap and memory.
Tools = the RAG service (course + student files) + web search + the tools of our MCP server.
"""
from typing import Annotated, TypedDict

import httpx
from ddgs import DDGS
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from config import LLM_MODEL, MAX_HISTORY, MAX_TOOL_ROUNDS, MCP_URL, RAG_URL

SYSTEM_PROMPT = """You are "DotPy Buddy", a friendly study tutor for the DotPy LLM course
(NLP & RNNs, Transformers, BERT/GPT, prompting & LangChain, RAG, LangGraph agents, speech AI, MCP).

How to answer:
- For any course topic, call `search_course` first and answer ONLY from what it returns.
  Cite every fact with its source label exactly as given, e.g. [Session_05_Presentation.pptx p.11].
- If the student asks about a file they uploaded ("my PDF", "the file", "this document"),
  use `search_my_files` and cite it the same way, e.g. [contract.pdf p.3].
- If neither covers it, say so, then you may use `web_search` and cite the URL.
- Use the study tools when the student wants to save notes, make flashcards or be quizzed.
  When quizzing, ask ONE question and wait for the student's answer before revealing it.
- LANGUAGE: always reply in the language of the student's last message, whatever the language
  of the sources. Arabic question -> answer in Egyptian Arabic (keep technical terms in English).
  English question -> English, even when the file is in Arabic.
- Be short and clear: at most ~120 words, no tables, because answers may be read aloud.

Refuse politely in one sentence, then offer study help, when asked to:
- write a full graded task or assignment for the student (give hints instead);
- give medical, legal or financial advice;
- do anything harmful or unrelated to learning."""


# ------------------------------------------------------------------
# 1. Tools
# ------------------------------------------------------------------
def rag_search(query: str, collection: str) -> str:
    response = httpx.get(f"{RAG_URL}/search", params={"query": query, "collection": collection}, timeout=300)
    response.raise_for_status()
    return response.json()["context"]

@tool
def search_course(query: str) -> str:
    """Search the DotPy course material (slides, task PDFs, code) and return
    the most relevant passages, each with its source label for citation.
    Use it first for ANY course topic. Write the query in English."""
    return rag_search(query, "course")

@tool
def search_my_files(query: str) -> str:
    """Search the files the student uploaded to their own knowledge base (PDF, Word, slides, notes).
    Use it whenever the student asks about "my file", "the PDF I uploaded", or a document of theirs."""
    files = httpx.get(f"{RAG_URL}/files").json()
    if not files:
        return "No files uploaded yet. Tell the student to upload one from the sidebar (📚 My files)."
    return f"Uploaded files: {', '.join(files)}\n\n" + rag_search(query, "my_files")

@tool
def web_search(query: str) -> str:
    """Search the web for things NOT in the course (news, latest versions).
    Returns title, URL and snippet. Use a short keyword query."""
    results = DDGS().text(query, max_results=3)
    return "\n".join(f"- {r['title']} ({r['href']}): {r['body'][:300]}" for r in results) or "No results."

TOOLS = [search_course, search_my_files, web_search]

async def load_mcp_tools():
    """Connect to our MCP server (its own service) and wrap its tools as LangChain tools."""
    client = MultiServerMCPClient({"study": {"url": MCP_URL, "transport": "streamable_http"}})
    return await client.get_tools()


# ------------------------------------------------------------------
# 2. State + helpers
# ------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]

def as_text(result) -> str:
    """MCP tools return content blocks [{"type": "text", "text": ...}]; the LLM only needs the text."""
    if isinstance(result, list):
        return "\n".join(b.get("text", str(b)) if isinstance(b, dict) else str(b) for b in result) or "(empty)"
    return str(result)

def build_context(messages):
    """What the LLM sees: the last 2 turns in full (e.g. a quiz answer from the previous turn),
    older turns only as question + final answer (tool outputs are long; this saves tokens)."""
    humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    cut = humans[-2] if len(humans) > 1 else 0
    older = [m for m in messages[:cut]
             if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]
    return older[-MAX_HISTORY:] + messages[cut:]

def tool_rounds(messages) -> int:
    """How many times the agent called tools since the student's last message."""
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    return sum(1 for m in messages[start:] if isinstance(m, AIMessage) and m.tool_calls)

def flatten(messages):
    """Tool calls/results -> plain text. Used at the loop cap: if the model still sees tool calls
    it may try another one (Groq then fails with 'tool_use_failed'); plain text forces an answer."""
    return [HumanMessage(f"[{m.name} result]\n{m.content}") if isinstance(m, ToolMessage) else m
            for m in messages if not (isinstance(m, AIMessage) and m.tool_calls)]


# ------------------------------------------------------------------
# 3. Graph:  START -> agent -> (tools -> agent)* -> END
# ------------------------------------------------------------------
def build_agent(tools, llm=None):
    llm = llm or ChatGroq(model=LLM_MODEL, temperature=0.3, max_retries=3)
    llm_with_tools = llm.bind_tools(tools)
    tools_by_name = {t.name: t for t in tools}

    async def agent_node(state: State):
        context = [SystemMessage(SYSTEM_PROMPT), *build_context(state["messages"])]
        if tool_rounds(state["messages"]) < MAX_TOOL_ROUNDS:
            reply = await llm_with_tools.ainvoke(context)
        else:   # loop cap reached: no tools any more, the model must answer with what it has
            reply = await llm.ainvoke(flatten(context) + [HumanMessage("Tool limit reached. Answer now.")])
        return {"messages": [reply]}

    async def tool_node(state: State):
        outputs = []
        for call in state["messages"][-1].tool_calls:
            try:
                result = await tools_by_name[call["name"]].ainvoke(call["args"])
            except Exception as e:   # a broken tool must never crash the chat
                result = f"ERROR: {type(e).__name__}: {e}"
            outputs.append(ToolMessage(content=as_text(result), tool_call_id=call["id"], name=call["name"]))
        return {"messages": outputs}

    def route(state: State):
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(State)
    g.add_node("agent", agent_node)
    g.add_node("tools", tool_node)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=InMemorySaver())   # memory per thread_id


async def astream_answer(agent, question: str, thread_id: str):
    """Stream one turn. Yields ("tool", name) when a tool runs and ("text", token) for the answer."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
    async for chunk, meta in agent.astream({"messages": [HumanMessage(question)]}, config,
                                           stream_mode="messages"):
        if isinstance(chunk, ToolMessage):
            yield "tool", chunk.name
        elif meta["langgraph_node"] == "agent" and chunk.content:
            yield "text", chunk.content
