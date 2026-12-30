from typing import TypedDict

# from langgraph.graph import MessagesState

class State(TypedDict):
    plan: str
    web_search: str
    web_sources: str
    doc_search : str
    fact_check: str
    final_response: str
    topic : str
    passed: bool
    search_query: str
    retries: int
    code : str
    code_generate :bool