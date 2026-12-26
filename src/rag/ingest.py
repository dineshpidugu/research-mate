from langchain_text_splitters import RecursiveCharacterTextSplitter
from .pdf_extraction import extract_data
import numpy as np

import uuid

PDF_NAME = "Final_PAPER.pdf"
data=extract_data(PDF_NAME)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500
      , chunk_overlap = 100 , separators=[". ","\n\n","\n"," "]
)


from .db import collection,embedding

for i in range(len(data)):
    chunks = text_splitter.split_text(data[i])

    # print(chunks)
    vectors =embedding.embed_documents(chunks)
    ids= [str(uuid.uuid4()) for _ in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=vectors,
            metadatas=[
            {
                "pdf": PDF_NAME,
                "page": i + 1
            }
            for _ in chunks
        ]

    )


# def retirve_data(query: str):
#     results = collection.query(
#         query_texts=query,
#         n_results=6
#     )
#     return results["documents"]


# x=retirve_data("arichetucre of my project unimodel facial recognization")

# print(x)