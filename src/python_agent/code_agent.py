import os
import subprocess
import sys
import tempfile
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from dotenv import load_dotenv

load_dotenv()

# --- Structured LLM Schemas ---
class GeneratedCode(BaseModel):
    code: str = Field(description="Complete, runnable Python code solving the task.")
    rationale: str = Field(description="Brief summary of the implementation approach.")


class CodeReviewResult(BaseModel):
    approved: bool = Field(
        description="True if code is safe, syntactically valid, and logically sound."
    )
    security_blocked: bool = Field(
        default=False,
        description="True if code attempts dangerous system/network/file access.",
    )
    feedback: str = Field(
        description="Specific issues, edge cases, or security risks to fix if not approved."
    )


# --- Graph State ---
class AgentState(TypedDict):
    task: str
    code: str
    review_approved: bool
    security_blocked: bool
    feedback: str
    stdout: str
    stderr: str
    has_error: bool
    retries: int
    max_retries: int
    final_response: str


# --- Models ---
generator_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
).with_structured_output(GeneratedCode)

reviewer_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.0,
).with_structured_output(CodeReviewResult)

corrector_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
).with_structured_output(GeneratedCode)


# --- Nodes ---
def generate_code_node(state: AgentState) -> dict:
    result: GeneratedCode = generator_llm.invoke([
        SystemMessage(
            content=(
                "You are an expert Python engineer. Write clean, self-contained, "
                "deterministic Python code that prints clear results to stdout."
            )
        ),
        HumanMessage(content=f"Task:\n{state['task']}"),
    ])
    return {
        "code": result.code,
        "feedback": "",
        "has_error": False,
    }


def review_code_node(state: AgentState) -> dict:
    review: CodeReviewResult = reviewer_llm.invoke([
        SystemMessage(
            content=(
                "You are a strict Python code reviewer and security auditor. "
                "Reject code that has syntax errors, obvious logic bugs, missing imports, "
                "or unsafe operations (subprocess, os.system, eval/exec on untrusted input, "
                "arbitrary file writes outside temp dirs, or network access). "
                "Set security_blocked=True for dangerous/malicious operations."
            )
        ),
        HumanMessage(
            content=(
                f"Task:\n{state['task']}\n\n"
                f"Candidate Code:\n```python\n{state['code']}\n```"
            )
        ),
    ])
    return {
        "review_approved": review.approved and not review.security_blocked,
        "security_blocked": review.security_blocked,
        "feedback": review.feedback,
        "has_error": not (review.approved and not review.security_blocked),
    }


def execute_code_node(state: AgentState) -> dict:
    # Isolated temp directory + sanitized env + hard timeout
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONIOENCODING": "utf-8",
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = os.path.join(tmpdir, "solution.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(state["code"])

        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            has_error = proc.returncode != 0
            err_text = proc.stderr.strip()
            return {
                "stdout": proc.stdout.strip(),
                "stderr": err_text,
                "feedback": err_text if has_error else "",
                "has_error": has_error,
            }
        except subprocess.TimeoutExpired:
            msg = "Execution timed out after 10 seconds."
            return {
                "stdout": "",
                "stderr": msg,
                "feedback": msg,
                "has_error": True,
            }
        except Exception as exc:
            msg = f"Sandbox runner error: {exc}"
            return {
                "stdout": "",
                "stderr": msg,
                "feedback": msg,
                "has_error": True,
            }


def correct_code_node(state: AgentState) -> dict:
    next_retry = state["retries"] + 1
    diagnostic = state["feedback"] or state["stderr"]
    result: GeneratedCode = corrector_llm.invoke([
        SystemMessage(
            content=(
                "You are a Python debugging specialist. Fix the code based on the "
                "task requirements and the review/execution error details. "
                "Return complete, runnable Python code."
            )
        ),
        HumanMessage(
            content=(
                f"Task:\n{state['task']}\n\n"
                f"Current Code:\n```python\n{state['code']}\n```\n\n"
                f"Stdout:\n{state['stdout']}\n\n"
                f"Error / Review Feedback:\n{diagnostic}"
            )
        ),
    ])
    return {
        "code": result.code,
        "retries": next_retry,
    }


def finalize_node(state: AgentState) -> dict:
    if state["security_blocked"]:
        response = (
            "Execution halted: the generated code was flagged for a security risk.\n"
            f"Details: {state['feedback']}"
        )
    elif not state["has_error"]:
        response = (
            f"Success (retries used: {state['retries']}/{state['max_retries']}).\n\n"
            f"Output:\n{state['stdout'] or '(no stdout)'}\n\n"
            f"Final Code:\n```python\n{state['code']}\n```"
        )
    else:
        response = (
            f"Failed after {state['retries']}/{state['max_retries']} retry attempts.\n\n"
            f"Last Error / Feedback:\n{state['feedback'] or state['stderr']}\n\n"
            f"Last Code Attempt:\n```python\n{state['code']}\n```"
        )
    return {"final_response": response}


def route_after_review(state: AgentState) -> Literal["execute", "correct", "finalize"]:
    if state["security_blocked"]:
        return "finalize"
    if state["review_approved"]:
        return "execute"
    if state["retries"] < state["max_retries"]:
        return "correct"
    return "finalize"


def route_after_execution(state: AgentState) -> Literal["finalize", "correct"]:
    if not state["has_error"]:
        return "finalize"
    if state["retries"] < state["max_retries"]:
        return "correct"
    return "finalize"


def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("generate", generate_code_node)
    graph.add_node("review", review_code_node)
    graph.add_node("execute", execute_code_node)
    graph.add_node("correct", correct_code_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "generate")
    graph.add_edge("generate", "review")

    graph.add_conditional_edges(
        "review",
        route_after_review,
        {
            "execute": "execute",
            "correct": "correct",
            "finalize": "finalize",
        },
    )

    graph.add_conditional_edges(
        "execute",
        route_after_execution,
        {
            "finalize": "finalize",
            "correct": "correct",
        },
    )
    graph.add_edge("correct", "review")
    graph.add_edge("finalize", END)

    return graph.compile()


def generate_code(task :str):
    initial_state = {
            "task": (
                task
            ),
            "code": "",
            "review_approved": False,
            "security_blocked": False,
            "feedback": "",
            "stdout": "",
            "stderr": "",
            "has_error": False,
            "retries": 0,
            "max_retries": 3,
            "final_response": "",
        }
    agent = build_agent()
    response = agent.invoke(initial_state)
    return response["final_response"]

if __name__ == "__main__":
    # assert os.environ.get("GEMINI_API_KEY"), "Set GEMINI_API_KEY before running."
    # agent = build_agent()
    initial_state = {
        "task": (
            "Compute the first 12 prime numbers, their sum, and verify whether "
            "the sum is itself prime."
        ),
        "code": "",
        "review_approved": False,
        "security_blocked": False,
        "feedback": "",
        "stdout": "",
        "stderr": "",
        "has_error": False,
        "retries": 0,
        "max_retries": 3,
        "final_response": "",
    }
    # result = agent.invoke()
    # print(result["final_response"])
    # print(result)
    agent = build_agent()

    for event in agent.stream(
        initial_state,
        stream_mode="updates"
    ):
        for node_name, output in event.items():

            print(f"\n{'=' * 20}")
            print("NODE:", node_name)
            print(f"{'=' * 20}")

            for key, value in output.items():
                print(f"{key}: {value}")