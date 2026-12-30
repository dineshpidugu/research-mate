from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from graph.state import State

class Plan(BaseModel):
    plan: str = Field(description="The full research plan with all its sections.")
    code_generate: bool = Field(description="True only if the topic needs Python code to be written.")


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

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
say what you assumed. Keep the plan short.

Also decide code_generate. Set it to true only if the user asks for code, a script or a program,
or the answer clearly needs runnable Python. Set it to false for explanations and research."""),
    ("human", "Topic: {topic}"),
])

chain = prompt | llm.with_structured_output(Plan)

def planner(state : State):
    result = chain.invoke({"topic": state["topic"]})
    return {"plan": result.plan, "code_generate": result.code_generate}


