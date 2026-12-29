from uuid import uuid4

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel, Field

from .retrieve import retrieve_data

load_dotenv()

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context.

Rules:
1. For greetings, thanks, or casual conversation (e.g., "hi", "hello", "bye"), respond politely and briefly. Do not refuse them.
2. For factual or task-based questions, answer using ONLY the provided context. Do not make up facts.
3. If a question cannot be answered from the context, respond with: "I don't have enough information to answer this question."
4. Keep answers clear, accurate, and concise.
5. You may use the earlier chat to understand follow-up questions.

Context:
{context}"""


class Answer(BaseModel):
    answer: str = Field(description="The reply to show the user")


class State(MessagesState):
    contexts: list[dict]


prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
])

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
chain = prompt | model.with_structured_output(Answer)


def chatbot(state: State):
    docs = retrieve_data(state["messages"][-1].content)
    response = chain.invoke({"context": docs, "history": state["messages"]})
    return {"messages": [AIMessage(response.answer)], "contexts": docs}


graph = StateGraph(State)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)
bot = graph.compile(checkpointer=InMemorySaver())


def query(text: str, thread_id: str | None = None) -> dict:
    config = {"configurable": {"thread_id": thread_id or str(uuid4())}}
    result = bot.invoke({"messages": [HumanMessage(content=text)]}, config=config)
    return {"response": result["messages"][-1].content, "contexts": result["contexts"]}


def main():
    thread_id = str(uuid4())
    while (question := input("You: ")) != "exit":
        print(query(question, thread_id)["response"])


if __name__ == "__main__":
    main()
