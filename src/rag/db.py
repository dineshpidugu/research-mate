from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DB_DIR = Path(__file__).resolve().parents[2] / "chroma_langchain_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(name="documents", embedding_function=None)
embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
