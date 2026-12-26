from .db import collection,embedding

TRESHOLD =0.7

def retirve_data(query: str):
    results = collection.query(
        # query_texts=query,
        query_embeddings= [embedding.embed_query(query)],
        n_results=5
    )
    # print(results)
    result=[]
    for distance , res in zip(results["distances"][0],results["documents"][0]):
        if distance<= TRESHOLD:
            result.append(res)
    print(result)
    return result


# print(retirve_data("arichetucre of my project unimodel facial recognization"))