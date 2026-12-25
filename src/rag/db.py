import chromadb

client = chromadb.PersistentClient(path="./chroma_langchain_db")

collection = client.get_or_create_collection(
    name="documents"
)