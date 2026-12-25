from langchain_text_splitters import RecursiveCharacterTextSplitter
from .pdf_extraction import extract_data
import numpy as np

data=extract_data("Final_PAPER.pdf")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 100
      , chunk_overlap =0 , separators=[". ","\n\n","\n",]
)

chunks = text_splitter.split_text(data)

# print(chunks)
from .db import collection

ids= [str(i) for i in range(len(chunks))]


collection.add(
    ids=ids,
    documents=chunks
)


# def retirve_data(query: str):
#     results = collection.query(
#         query_texts=query,
#         n_results=6
#     )
#     return results["documents"]


# x=retirve_data("arichetucre of my project unimodel facial recognization")

# print(x)