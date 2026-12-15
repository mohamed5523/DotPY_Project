"""
Session 6 · DotPy LLM Track
Tiny research agent with LangGraph.
    pip install langgraph langchain-openai langchain-core
Set OPENAI_API_KEY.
"""
from typing import TypedDict, Annotated
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
import math, json

# ------------------------------------------------------------------
# 1. Tools
# ------------------------------------------------------------------
@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression and return the number as a string."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {"math": math}))
    except Exception as e:
        return f"ERROR: {e}"

@tool
def wiki_lookup(term: str) -> str:
    """Look up a term in an internal mini knowledge base."""
    kb = {
        "transformer": "A 2017 neural architecture based on self-attention.",
        "bert": "Encoder-only Transformer pretrained with masked LM.",
        "gpt": "Decoder-only Transformer trained to predict the next token.",
        "rag": "Retrieval-Augmented Generation: fetch documents, then answer.",
    }
    return kb.get(term.lower(), "No entry found.")

@tool
def web_search(query: str) -> str:
    """Pretend web search — returns a canned snippet. Replace with Tavily / SerpAPI."""
    return f"[fake result] top hit for '{query}' says everything about it."

TOOLS = [calculator, wiki_lookup, web_search]

# ------------------------------------------------------------------
# 2. State
# ------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# ------------------------------------------------------------------
# 3. Nodes
# ------------------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(TOOLS)

SYS = SystemMessage(content=(
    "You are DotPyResearch, a small research agent. "
    "Use tools whenever helpful. When you know the answer, respond directly."
))

def agent_node(state: AgentState):
    reply = llm.invoke([SYS] + state["messages"])
    return {"messages": [reply]}

def tool_node(state: AgentState):
    last = state["messages"][-1]
    outputs = []
    for call in last.tool_calls:
        fn = {t.name: t for t in TOOLS}[call["name"]]
        result = fn.invoke(call["args"])
        outputs.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    return {"messages": outputs}

def route(state: AgentState):
    """Loop until the agent stops calling tools."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END

# ------------------------------------------------------------------
# 4. Build the graph
# ------------------------------------------------------------------
g = StateGraph(AgentState)
g.add_node("agent", agent_node)
g.add_node("tools", tool_node)
g.set_entry_point("agent")
g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
g.add_edge("tools", "agent")
app = g.compile()

# ------------------------------------------------------------------
# 5. Run
# ------------------------------------------------------------------
question = "Look up 'transformer' in wiki, then compute 12 * (4 + 3)."
result = app.invoke({"messages": [HumanMessage(content=question)]})
print("\n=== Trace ===")
for m in result["messages"]:
    role = type(m).__name__
    print(f"[{role}] {getattr(m, 'content', '')}")
