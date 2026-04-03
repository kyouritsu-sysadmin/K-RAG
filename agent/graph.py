"""
LangGraph workflow definition.

Wires all nodes into a StateGraph with conditional edges
for empty-result handling.

Usage:
    from agent.graph import create_graph
    graph = create_graph()
    result = graph.invoke({"raw_query": "営業部の2024年アクションプラン"})
"""
import logging

from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.prompts import NO_RESULTS_RESPONSE
from agent.nodes.query_reformulator import reformulate_query
from agent.nodes.retriever import retrieve
from agent.nodes.reranker import rerank
from agent.nodes.context_assembler import assemble_context
from agent.nodes.analyst import analyze

logger = logging.getLogger(__name__)


def _check_retrieved(state: dict) -> str:
    """Routes based on whether vector search returned any children."""
    if state.get("retrieved_children"):
        return "has_results"
    return "no_results"


def _check_reranked(state: dict) -> str:
    """Routes based on whether any chunks passed the reranker threshold."""
    if state.get("reranked_children"):
        return "has_reranked"
    return "no_results"


def _check_reformulator(state: dict) -> str:
    """Routes to no_results if the input guardrail blocked the query."""
    if state.get("error_message"):
        return "blocked"
    return "ok"


def _no_results_handler(state: dict) -> dict:
    """Returns a structured no-results response, surfacing guardrail errors when present."""
    logger.info("Pipeline terminated: no relevant documents found.")
    answer = state.get("error_message") or NO_RESULTS_RESPONSE
    return {"final_answer": answer, "citations": []}


def create_context_graph():
    """Builds a graph that stops after context assembly (no analyst node).
    Used by the streaming endpoint to get context_documents before streaming tokens."""
    workflow = StateGraph(AgentState)

    workflow.add_node("query_reformulator", reformulate_query)
    workflow.add_node("retriever", retrieve)
    workflow.add_node("reranker", rerank)
    workflow.add_node("context_assembler", assemble_context)
    workflow.add_node("no_results", _no_results_handler)

    workflow.set_entry_point("query_reformulator")

    workflow.add_conditional_edges(
        "query_reformulator", _check_reformulator,
        {"ok": "retriever", "blocked": "no_results"},
    )
    workflow.add_conditional_edges(
        "retriever", _check_retrieved,
        {"has_results": "reranker", "no_results": "no_results"},
    )
    workflow.add_conditional_edges(
        "reranker", _check_reranked,
        {"has_reranked": "context_assembler", "no_results": "no_results"},
    )
    workflow.add_edge("context_assembler", END)
    workflow.add_edge("no_results", END)

    return workflow.compile()


def create_graph():
    """Builds and compiles the LangGraph StateGraph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("query_reformulator", reformulate_query)
    workflow.add_node("retriever", retrieve)
    workflow.add_node("reranker", rerank)
    workflow.add_node("context_assembler", assemble_context)
    workflow.add_node("analyst", analyze)
    workflow.add_node("no_results", _no_results_handler)

    workflow.set_entry_point("query_reformulator")

    workflow.add_conditional_edges(
        "query_reformulator", _check_reformulator,
        {"ok": "retriever", "blocked": "no_results"},
    )

    workflow.add_conditional_edges(
        "retriever", _check_retrieved,
        {"has_results": "reranker", "no_results": "no_results"},
    )

    workflow.add_conditional_edges(
        "reranker", _check_reranked,
        {"has_reranked": "context_assembler", "no_results": "no_results"},
    )

    workflow.add_edge("context_assembler", "analyst")
    workflow.add_edge("analyst", END)
    workflow.add_edge("no_results", END)

    compiled = workflow.compile()
    logger.info("RAG graph compiled.")
    return compiled
