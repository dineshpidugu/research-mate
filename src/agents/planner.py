from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

from graph.state import State
llm = GoogleGenerativeAI(
    model="gemini-2.5-flash"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are the planner in a research pipeline. You do not answer the topic yourself.
You write the plan that the next agents follow:
1. Web research: searches the web.
2. Document search: searches the local documents.
3. Fact check: verifies the claims the first two found.
4. Final response: writes the answer.

Write the plan with these sections:
- Goal: one sentence on what the final answer must cover.
- Questions: 3 to 5 specific questions that together cover the topic.
- Web search queries: up to 5 short search queries.
- Document search queries: up to 5 short queries for the local documents.
- Facts to check: the claims, numbers or dates most likely to be wrong or out of date.
- Answer outline: the headings of the final answer, in order.

Do not state facts about the topic as if they were confirmed. If the topic is vague,
say what you assumed. Keep the plan short."""),
    ("human", "Topic: {topic}"),
])

chain = prompt | llm | StrOutputParser()

def planner(state : State):
    return {"plan": chain.invoke({"topic": state["topic"]})}


