from .db import collection, embedding

MAX_DISTANCE = 0.7
TOP_K = 5


def retrieve_data(query: str) -> list[dict]:
    results = collection.query(
        query_embeddings=[embedding.embed_query(query)],
        n_results=TOP_K,
    )
    matches = zip(results["distances"][0], results["documents"][0], results["metadatas"][0])
    return [
        {"text": text, "page": meta["page"], "pdf": meta["pdf"]}
        for distance, text, meta in matches
        if distance <= MAX_DISTANCE
    ]
