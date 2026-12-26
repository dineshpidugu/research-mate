
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import MessagesState ,StateGraph , START ,END


from dotenv import load_dotenv
from rag.retreive import retirve_data
load_dotenv()

    


prompt = ChatPromptTemplate.from_messages([
    ("system", """
   You are a helpful AI assistant that answers questions based on the provided context.

Rules:
1. For greetings, thanks, or casual conversation (e.g., "hi", "hello", "bye"), respond politely and briefly—do not refuse them.
2. For factual or task-based questions, answer using ONLY the provided context. Do not make up facts.
3. If a question cannot be answered from the context, respond with: "I don't have enough information to answer this question."
4. Keep answers clear, accurate, and concise.
5. For some information u can prefer to the previous chat also

Context:
{context}

    
    """),
    MessagesPlaceholder(variable_name="history")
    # ,("human", "{question}")
])

model = init_chat_model(
    "gemini-2.5-flash",
    model_provider="google_genai"
)

chain = prompt | model | StrOutputParser()
def chatbot(state:MessagesState):
    question = state["messages"][-1].content
    context = retirve_data(question)

    response = chain.invoke({
        "context": context,
        "history": state["messages"]
    })

    return {
        "messages" :
        [AIMessage(response)]
    }

graph  = StateGraph(MessagesState)
graph.add_node("chatbot",chatbot)
graph.add_edge(START,"chatbot")
graph.add_edge("chatbot", END)
bot = graph.compile(checkpointer=InMemorySaver())

config = {
    "configurable": {
        "thread_id": "user_1"
    }
}

question = input("You:")
while question !="exit":
    result = bot.invoke(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config=config
    )

    print("AI:", result["messages"][-1].content)

    question = input("You:")
    
