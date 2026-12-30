from graph.state import State
from python_agent import generate_code


def coder(state: State):
    return {"code": generate_code(state["topic"])}


def route_after_plan(state: State):
    nodes = ["websearch", "docsearch"]
    if state["code_generate"]:
        nodes.append("coder")
    return nodes
