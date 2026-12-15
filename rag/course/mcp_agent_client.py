"""
Session 8 · DotPy LLM Track
Use the MCP notes server from a LangGraph agent.

    pip install langchain-mcp-adapters langgraph langchain-openai
"""
import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


async def main():
    client = MultiServerMCPClient({
        "notes": {
            "command": "python",
            "args": ["mcp_notes_server.py"],
            "transport": "stdio",
        }
    })
    tools = await client.get_tools()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = create_react_agent(llm, tools)

    r = await agent.ainvoke({"messages": [
        ("user", "Create a note titled 'DotPy meeting' with body 'Discuss session 8.' Then list all notes.")
    ]})
    for m in r["messages"]:
        print(f"[{type(m).__name__}] {getattr(m, 'content', '')}")

if __name__ == "__main__":
    asyncio.run(main())
