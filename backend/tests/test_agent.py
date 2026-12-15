"""Agent graph tests with a fake LLM: no API key and no network needed."""
import asyncio

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agent import astream_answer, build_agent, build_context
from config import MAX_TOOL_ROUNDS


def fake_llm(*replies):
    """A fake model: replays `replies` while tools are bound; without tools (the loop cap) it says 'final answer'."""
    class FakeLLM(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return FakeMessagesListChatModel(responses=list(replies))
    return FakeLLM(responses=[AIMessage("final answer")])

def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "call_1"}])

@tool
def echo(text: str) -> str:
    """Echo the text back."""
    return f"echo: {text}"

def run(agent, question="hi"):
    result = asyncio.run(agent.ainvoke({"messages": [("user", question)]}, {"configurable": {"thread_id": "t"}}))
    return result["messages"]


def test_agent_calls_tool_then_answers():
    agent = build_agent([echo], fake_llm(call("echo", text="RAG"), AIMessage("RAG means retrieval")))
    messages = run(agent)
    assert isinstance(messages[2], ToolMessage) and messages[2].content == "echo: RAG"
    assert messages[-1].content == "RAG means retrieval"

def test_loop_cap_forces_a_final_answer():
    always_tool = [call("echo", text=str(i)) for i in range(10)]   # a model that never stops calling tools
    agent = build_agent([echo], fake_llm(*always_tool))
    messages = run(agent)
    assert sum(isinstance(m, ToolMessage) for m in messages) == MAX_TOOL_ROUNDS
    assert messages[-1].content == "final answer"

def test_unknown_tool_returns_error_instead_of_crashing():
    agent = build_agent([echo], fake_llm(call("delete_everything"), AIMessage("sorry")))
    messages = run(agent)
    assert messages[2].content.startswith("ERROR")
    assert messages[-1].content == "sorry"

def test_context_keeps_last_two_turns_and_compacts_older_ones():
    messages = [HumanMessage("q1"), call("echo", text="a"), ToolMessage("long RAG output", tool_call_id="call_1"),
                AIMessage("a1"),
                HumanMessage("quiz me"), call("quiz_me"), ToolMessage("answer: Retrieval", tool_call_id="call_1"),
                AIMessage("What does R mean?"),
                HumanMessage("Retrieval?")]
    context = build_context(messages)
    assert [m.content for m in context[:2]] == ["q1", "a1"]               # old turn: no tool traffic
    assert any(m.content == "answer: Retrieval" for m in context)         # previous turn kept in full

def test_stream_yields_tool_events_and_text():
    agent = build_agent([echo], fake_llm(call("echo", text="x"), AIMessage("done")))

    async def collect():
        return [event async for event in astream_answer(agent, "hi", "t")]

    events = asyncio.run(collect())
    assert ("tool", "echo") in events
    assert "".join(v for kind, v in events if kind == "text") == "done"
