from langchain_text_splitters import RecursiveCharacterTextSplitter

from .db import collection, embedding
from .pdf_extraction import extract_pages

PDF_NAME = "Final_PAPER.pdf"

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=100, separators=[". ", "\n\n", "\n", " "]
)


def ingest(pdf_name: str) -> int:
    ids, chunks, metadatas = [], [], []
    for page_number, page_text in enumerate(extract_pages(pdf_name), 1):
        for index, chunk in enumerate(splitter.split_text(page_text)):
            ids.append(f"{pdf_name}-p{page_number}-c{index}")
            chunks.append(chunk)
            metadatas.append({"pdf": pdf_name, "page": page_number})

    vectors = embedding.embed_documents(chunks)
    collection.delete(where={"pdf": pdf_name})
    collection.add(ids=ids, documents=chunks, embeddings=vectors, metadatas=metadatas)
    return len(chunks)


if __name__ == "__main__":
    print(f"Stored {ingest(PDF_NAME)} chunks from {PDF_NAME}")
