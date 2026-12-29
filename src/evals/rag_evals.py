import json
from pathlib import Path
import asyncio
from ragas.llms import llm_factory 
from ragas.embeddings.base import embedding_factory
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from ragas import Dataset

load_dotenv()

# retry each request on 429 (rate limit) and 503 (busy), waiting longer each time
client = genai.Client(
    api_key=os.environ["GOOGLE_API_KEY"],
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=10, initial_delay=5, max_delay=60)
    ),
)
llm = llm_factory("gemini-2.5-flash",provider="google" , client=client)


from ragas.metrics.collections import (
    AnswerRelevancy, Faithfulness , NoiseSensitivity , ContextPrecision , ContextRecall
)
embeddings = embedding_factory("google", model="gemini-embedding-001", client=client)

metrics = [
    AnswerRelevancy(llm,embeddings=embeddings)
    ,Faithfulness(llm=llm)
    ,NoiseSensitivity(llm=llm)
    ,ContextRecall(llm=llm)
    ,ContextPrecision(llm=llm)
]
DIR_PATH= Path(__file__).resolve().parent.parent / "datasets"


async def main():
    with open(DIR_PATH / "data.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    totals = [0] * len(metrics)

    for number, val in enumerate(data, start=1):
        user_input = val["user_input"]
        response = val["response"]
        reference = val["reference"]
        contexts = val["retrieved_contexts"]

        inputs = [
            dict(user_input=user_input, response=response),
            dict(user_input=user_input, response=response, retrieved_contexts=contexts),
            dict(user_input=user_input, response=response, reference=reference, retrieved_contexts=contexts),
            dict(user_input=user_input, reference=reference, retrieved_contexts=contexts),
            dict(user_input=user_input, reference=reference, retrieved_contexts=contexts),
        ]

        # print(f"\nQuestion {number}: {user_input}", flush=True)
        for i, metric in enumerate(metrics):
            value = (await metric.ascore(**inputs[i])).value
            totals[i] += value
            print(f"  {metric.name}: {value:.2f}", flush=True)

    print(f"\nAverage over {len(data)} questions")
    for metric, total in zip(metrics, totals):
        note = " (lower is better)" if metric.name == "noise_sensitivity" else ""
        print(f"  {metric.name}: {total / len(data):.2f}{note}")


asyncio.run(main())