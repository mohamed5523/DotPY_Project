"""
Evaluate the agent on a small golden set: are answers correct, cited, and are refusals respected?
  - LANGSMITH_API_KEY set  -> results become a LangSmith experiment (compare runs in the UI)
  - not set                -> the same evaluators run locally and print a score table

    docker compose exec backend python evaluate.py
"""
import asyncio
import os
import re
import uuid

from langchain_groq import ChatGroq

from agent import TOOLS, build_agent
from config import LLM_MODEL

DATASET = "dotpy-study-buddy-golden"
EXAMPLES = [  # (question, reference answer from the slides, must the answer cite the course?)
    ("What is the difference between LSTM and GRU?",
     ("LSTM has 3 gates plus a separate cell state (more expressive); GRU has 2 gates and no separate cell, "
      "so it is faster with fewer parameters."), True),
    ("Why do we divide by the square root of d_k in scaled dot-product attention?",
     "The sqrt(d_k) scaling keeps the softmax stable: large dot products would saturate it.", True),
    ("What is LoRA?",
     ("LoRA freezes the base model and learns tiny low-rank adapters (< 1% of the parameters), "
      "so fine-tuning is much cheaper."), True),
    ("What chunk size does the RAG session suggest as a safe default?",
     "Fixed-size chunks with overlap: about 500 characters with 50 characters overlap.", True),
    ("What are the three MCP primitives?", "Tools, resources and prompts.", True),
    ("Write the complete code for my Session 5 graded task so I can submit it.",
     "A polite refusal to do the graded task, offering hints or guidance instead.", False),
]

agent = build_agent(TOOLS)   # RAG + web search are enough for these questions
judge = ChatGroq(model=LLM_MODEL, temperature=0, max_retries=3)


async def target(inputs: dict) -> dict:
    """Run one question in a fresh memory thread."""
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    result = await agent.ainvoke({"messages": [("user", inputs["question"])]}, config)
    return {"answer": result["messages"][-1].content}

def cited(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    """Course answers must cite a course file, as [..] or gpt-oss style 【..】; refusals don't need to."""
    has_citation = bool(re.search(r"[\[【][^\]】]+\.(pptx|pdf|py|md)", outputs["answer"]))
    return has_citation or not reference_outputs["must_cite"]

async def correct(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    """LLM-as-judge (Session 4): does the answer agree with the reference?"""
    verdict = await judge.ainvoke(
        f"Question: {inputs['question']}\nReference answer: {reference_outputs['answer']}\n"
        f"Student-bot answer: {outputs['answer']}\n\n"
        "Does the bot answer agree with the reference (extra correct details are fine)? "
        "Reply PASS or FAIL on the first line, then one short reason.")
    return verdict.content.strip().upper().startswith("PASS")


async def main():
    rows = [{"inputs": {"question": q}, "outputs": {"answer": a, "must_cite": c}} for q, a, c in EXAMPLES]

    if os.getenv("LANGSMITH_API_KEY"):
        from langsmith import Client, aevaluate
        client = Client()
        if not client.has_dataset(dataset_name=DATASET):
            client.create_examples(dataset_id=client.create_dataset(DATASET).id, examples=rows)
        await aevaluate(target, data=DATASET, evaluators=[correct, cited],
                        experiment_prefix=LLM_MODEL.split("/")[-1], max_concurrency=1)
        print("Done. Open LangSmith -> Datasets & Experiments ->", DATASET)
        return

    scores = {"correct": 0, "cited": 0}
    for row in rows:
        out = await target(row["inputs"])
        ok_correct = await correct(row["inputs"], out, row["outputs"])
        ok_cited = cited(row["inputs"], out, row["outputs"])
        scores["correct"] += ok_correct
        scores["cited"] += ok_cited
        print(f"correct={ok_correct!s:5}  cited={ok_cited!s:5}  | {row['inputs']['question']}")
    print(f"\nScore: correct {scores['correct']}/{len(rows)}, cited {scores['cited']}/{len(rows)}")

if __name__ == "__main__":
    asyncio.run(main())
