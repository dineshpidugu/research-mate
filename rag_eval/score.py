"""Score the answers saved by rag.collect.

Run from the rag_eval folder:
    uv run python score.py
"""
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, Faithfulness

load_dotenv()

ANSWERS = Path(__file__).resolve().parent / "evals" / "datasets" / "my_answers.json"

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
llm = llm_factory("gemini-2.5-flash", provider="google", client=client, max_tokens=8192)


def average(values):
    return f"{sum(values) / len(values):.2f} ({len(values)} questions)" if values else "n/a"


async def main():
    rows = json.loads(ANSWERS.read_text(encoding="utf-8"))
    scores = {name: [] for name in
              ("page_hit", "page_precision", "used_page_hit", "refused", "faithfulness", "context_recall")}

    for r in rows:
        found = {}
        if r["type"] == "offtopic":
            found["refused"] = float("don't have enough information" in r["response"].lower())
        else:
            pages = r["retrieved_pages"]
            expected = r["expected_page"]
            found["page_hit"] = float(expected in pages)
            found["page_precision"] = pages.count(expected) / len(pages) if pages else 0.0
            found["used_page_hit"] = float(expected in r["used_pages"])

            if r["retrieved_contexts"]:
                faith = await Faithfulness(llm=llm).ascore(
                    user_input=r["user_input"], response=r["response"],
                    retrieved_contexts=r["retrieved_contexts"])
                recall = await ContextRecall(llm=llm).ascore(
                    user_input=r["user_input"], reference=r["reference"],
                    retrieved_contexts=r["retrieved_contexts"])
                found["faithfulness"] = faith.value
                found["context_recall"] = recall.value
            else:
                found["context_recall"] = 0.0

        for name, value in found.items():
            scores[name].append(value)
        print(r["id"], r["user_input"], {k: round(v, 2) for k, v in found.items()})

    print("\nAverages")
    for name, values in scores.items():
        print(f"  {name}: {average(values)}")


asyncio.run(main())
