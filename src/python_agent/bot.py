
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from dotenv import load_dotenv
from rag.retreive import retirve_data
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

load_dotenv()

history=ChatMessageHistory()

def get_session_history():
    # print(history)
    return history
    

prompt = ChatPromptTemplate.from_messages([
    ("system", """
   You are a helpful AI assistant that answers questions based on the provided context.

Rules:
1. For greetings, thanks, or casual conversation (e.g., "hi", "hello", "bye"), respond politely and briefly—do not refuse them.
2. For factual or task-based questions, answer using ONLY the provided context. Do not make up facts.
3. If a question cannot be answered from the context, respond with: "I don't have enough information to answer this question."
4. Keep answers clear, accurate, and concise.
5. Mention sources when available in the context.

Context:
{context}

    
    """),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

model = init_chat_model(
    "gemini-2.5-flash",
    model_provider="google_genai"
)

chain = prompt | model | StrOutputParser()

conversation = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

question = input()
while question!="exit":

    context = retirve_data(question)

    response = conversation.invoke({
        "context": context,
        "question": question
    })

    print(response)
    question = input()
