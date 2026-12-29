import csv
import json
from pathlib import Path

from .bot import query

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"
LIMIT = 4


def collect(limit: int = LIMIT) -> list[dict]:
    with open(DATASETS_DIR / "paper_questions.csv", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))[:limit]

    threads = {}
    results = []
    for row in rows:
        threads[row["id"]] = threads.get(row["follows"], row["id"])
        result = query(row["question"], threads[row["id"]])
        results.append({
            "user_input": row["question"],
            "retrieved_contexts": [doc["text"] for doc in result["contexts"]],
            "reference": row["reference"],
            "response": result["response"],
        })
        print(row["question"], "  ", result["response"])
    return results


def main():
    results = collect()
    with open(DATASETS_DIR / "data.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


if __name__ == "__main__":
    main()
