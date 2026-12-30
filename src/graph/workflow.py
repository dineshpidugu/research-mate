from langgraph.graph import END, START, StateGraph

from agents import (
    coder,
    docsearch,
    fact_check,
    final_answer,
    planner,
    route_after_check,
    route_after_plan,
    websearch,
)
from .state import State

graph = StateGraph(State)

graph.add_node("planner", planner)
graph.add_node("docsearch", docsearch)
graph.add_node("websearch", websearch)
graph.add_node("fact_checker", fact_check)
graph.add_node("coder", coder)
graph.add_node("final_answer", final_answer, defer=True)

graph.add_edge(START, "planner")
graph.add_conditional_edges("planner", route_after_plan, ["websearch", "docsearch", "coder"])
graph.add_edge("coder", "final_answer")
graph.add_edge("docsearch", "fact_checker")
graph.add_edge("websearch", "fact_checker")
graph.add_conditional_edges("fact_checker", route_after_check, ["websearch", "final_answer"])
graph.add_edge("final_answer", END)

workflow = graph.compile()


def main():
    topic = input("Topic: ")
    for event in workflow.stream({"topic": topic}, stream_mode="updates"):
        for node, output in event.items():
            print(f"\n--- {node} ---")
            if node == "final_answer":
                print(output["final_response"])
                # print(output)


if __name__ == "__main__":
    main()
