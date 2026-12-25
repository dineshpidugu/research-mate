from .db import collection

def retirve_data(query: str):
    results = collection.query(
        query_texts=query,
        n_results=5
    )
    return results["documents"]


# print(retirve_data("arichetucre of my project unimodel facial recognization"))