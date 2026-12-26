import chromadb
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

client = chromadb.PersistentClient(path="./chroma_langchain_db")

embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

collection = client.get_or_create_collection(
    name="documents",
    embedding_function=None
)

