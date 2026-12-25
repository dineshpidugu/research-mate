from dataclasses import asdict, dataclass
import json
import os
import subprocess
import sys
import tempfile

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


@dataclass
class ExecutionResult:
    success: bool
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool = False
    error_summary: str = ""


def run_python_sandbox(code: str, timeout_seconds: int = 10) -> ExecutionResult:
    """Execute Python code in an isolated subprocess with a sanitized environment."""
    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONIOENCODING": "utf-8",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = os.path.join(tmpdir, "candidate.py")
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(code)

        try:
            proc = subprocess.run(
                [sys.executable, "-I", script_path],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            stdout = proc.stdout.strip()
            stderr = proc.stderr.strip()
            success = proc.returncode == 0
            error_summary = "" if success else (stderr or f"Exited with code {proc.returncode}")
            return ExecutionResult(
                success=success,
                stdout=stdout,
                stderr=stderr,
                returncode=proc.returncode,
                timed_out=False,
                error_summary=error_summary,
            )
        except subprocess.TimeoutExpired as exc:
            partial_out = (
                (exc.stdout or "").decode("utf-8", errors="replace").strip()
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "").strip()
            )
            partial_err = (
                (exc.stderr or "").decode("utf-8", errors="replace").strip()
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "").strip()
            )
            return ExecutionResult(
                success=False,
                stdout=partial_out,
                stderr=partial_err,
                returncode=None,
                timed_out=True,
                error_summary=f"Execution timed out after {timeout_seconds} seconds.",
            )
        except Exception as exc:
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                returncode=None,
                timed_out=False,
                error_summary=f"Sandbox runner failure: {exc}",
            )


@tool
def execute_python_code(code: str, timeout_seconds: int = 10) -> str:
    """
    Execute self-contained Python code in an isolated temporary directory and return
    a JSON string containing success, stdout, stderr, returncode, timed_out, and error_summary.
    """
    result = run_python_sandbox(code=code, timeout_seconds=timeout_seconds)
    return json.dumps(asdict(result), indent=2)


class ReviewVerdict(BaseModel):
    approved: bool = Field(description="True if safe, syntactically valid, and logically sound.")
    security_blocked: bool = Field(
        default=False,
        description="True if unsafe OS/network/eval/file operations are attempted.",
    )
    feedback: str = Field(description="Specific issues to fix when not approved.")


def review_candidate_code(reviewer: ChatGoogleGenerativeAI, task: str, code: str) -> ReviewVerdict:
    """Audit candidate code before executing it in the sandbox."""
    return reviewer.invoke([
        SystemMessage(
            content=(
                "You are a strict Python code reviewer and security auditor. "
                "Reject code with syntax errors, logic bugs, missing imports, or unsafe "
                "operations (subprocess, os.system, eval/exec, network access, file access "
                "outside the working directory). Set security_blocked=True for dangerous code."
            )
        ),
        HumanMessage(content=f"Task:\n{task}\n\nCandidate Code:\n```python\n{code}\n```"),
    ])


def run_tool_calling_agent(task: str, max_steps: int = 6) -> str:
    base_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    coder_with_tools = base_llm.bind_tools([execute_python_code])
    reviewer = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", temperature=0.0
    ).with_structured_output(ReviewVerdict)

    tools_by_name = {"execute_python_code": execute_python_code}

    messages: list[BaseMessage] = [
        SystemMessage(
            content=(
                "You are a Python execution agent. Call `execute_python_code` to run and "
                "verify your code. If execution fails or returns errors, inspect the "
                "`ToolMessage` JSON, fix the code, and call `execute_python_code` again "
                "until it succeeds. Once verified, present the final answer clearly."
            )
        ),
        HumanMessage(content=task),
    ]

    for _ in range(max_steps):
        ai_msg: AIMessage = coder_with_tools.invoke(messages)
        messages.append(ai_msg)

        if not ai_msg.tool_calls:
            return ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)

        for tool_call in ai_msg.tool_calls:
            call_id = tool_call["id"]
            tool_name = tool_call["name"]
            args = tool_call.get("args", {})

            selected_tool = tools_by_name.get(tool_name)
            if selected_tool is None:
                payload = json.dumps({"success": False, "error_summary": f"Unknown tool: {tool_name}"})
                messages.append(ToolMessage(content=payload, tool_call_id=call_id))
                continue

            if tool_name == "execute_python_code":
                candidate_code = args.get("code", "")
                verdict = review_candidate_code(reviewer, task=task, code=candidate_code)

                if verdict.security_blocked:
                    payload = json.dumps({
                        "success": False,
                        "security_blocked": True,
                        "error_summary": f"Blocked by security review: {verdict.feedback}",
                    })
                    messages.append(ToolMessage(content=payload, tool_call_id=call_id))
                    continue

                if not verdict.approved:
                    payload = json.dumps({
                        "success": False,
                        "review_rejected": True,
                        "error_summary": f"Review rejected code: {verdict.feedback}",
                    })
                    messages.append(ToolMessage(content=payload, tool_call_id=call_id))
                    continue

            tool_output = selected_tool.invoke(args)
            messages.append(
                ToolMessage(
                    content=tool_output if isinstance(tool_output, str) else json.dumps(tool_output),
                    tool_call_id=call_id,
                )
            )

    return "Stopped after reaching maximum tool-calling steps without a final answer."


if __name__ == "__main__":
    assert os.environ.get("GEMINI_API_KEY"), "Set GEMINI_API_KEY before running."
    final_text = run_tool_calling_agent(
        "Write and run Python code to find all Armstrong numbers between 100 and 999, then print their count and sum."
    )
    print(final_text)