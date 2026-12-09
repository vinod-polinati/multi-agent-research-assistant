"""
LangGraph StateGraph — Orchestrates the research pipeline.

Builds the supervisor → web_researcher → paper_reader → critic → synthesizer
graph with conditional edges implementing the routing logic from the PRD.
"""

from __future__ import annotations

from langgraph.graph import StateGraph, END

from config import MAX_ITERATIONS, QUALITY_THRESHOLD
from state import ResearchState
from agents.supervisor import supervisor_node
from agents.web_researcher import web_researcher_node
from agents.paper_reader import paper_reader_node
from agents.critic import critic_node
from agents.synthesizer import synthesizer_node


def post_paper_reader_router(state: ResearchState) -> str:
    """Conditional edge after paper_reader: skip critic in quick mode."""
    if state.get("depth") == "quick":
        return "synthesizer"
    return "critic"


def post_critic_router(state: ResearchState) -> str:
    """Conditional edge after critic: loop back to supervisor or synthesize."""
    if (
        state.get("critique", {}).get("quality_score", 10) < QUALITY_THRESHOLD
        and state.get("iterations", 0) < MAX_ITERATIONS
        and state.get("follow_up_queries")
    ):
        return "supervisor"
    return "synthesizer"


def build_graph() -> StateGraph:
    """Construct and compile the research pipeline graph."""

    graph = StateGraph(ResearchState)

    # ── Add nodes ──────────────────────────────────────────────────────
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("web_researcher", web_researcher_node)
    graph.add_node("paper_reader", paper_reader_node)
    graph.add_node("critic", critic_node)
    graph.add_node("synthesizer", synthesizer_node)

    # ── Entry point ────────────────────────────────────────────────────
    graph.set_entry_point("supervisor")

    # ── Sequential edges through planning & research ───────────────────
    graph.add_edge("supervisor", "web_researcher")
    graph.add_edge("web_researcher", "paper_reader")

    # ── Skip critic in quick mode; run critic in deep mode ─────────────
    graph.add_conditional_edges(
        "paper_reader",
        post_paper_reader_router,
        {
            "critic": "critic",
            "synthesizer": "synthesizer",
        },
    )

    # ── Critic either loops back for follow-up research or synthesizes ─
    graph.add_conditional_edges(
        "critic",
        post_critic_router,
        {
            "supervisor": "supervisor",
            "synthesizer": "synthesizer",
        },
    )

    # ── Synthesizer → done ─────────────────────────────────────────────
    graph.add_edge("synthesizer", END)

    return graph.compile()
