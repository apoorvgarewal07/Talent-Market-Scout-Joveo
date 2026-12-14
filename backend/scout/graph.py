"""LangGraph workflow definition for Talent Market Scout."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from langgraph.runtime import Runtime

from .config import BATCH_SIZE, MAX_BROADEN_RETRIES, MAX_TOOL_CALLS_PER_ATTEMPT, MIN_RELEVANT_POSTINGS
from .nodes.analyse import analyse_batch
from .nodes.brief import aggregate, render_node, write_brief
from .nodes.clarify import apply_answers, ask_user, assess_request, intake
from .nodes.search import (
    broaden_search,
    fetch_agent,
    plan_search,
    process_postings,
    review_plan,
    tools_node,
)
from .state import ScoutState


def intake_with_store(state: ScoutState, runtime: Runtime) -> dict[str, Any]:
    """LangGraph injects its store through the node runtime."""
    return intake(state, store=runtime.store)


def route_after_assess(state: ScoutState) -> str:
    """Route to ask_user when unclear, or directly to plan_search when clear."""
    if state.get("is_clear", True):
        return "plan_search"
    return "ask_user"


def route_after_fetch(state: ScoutState) -> str:
    """Route to tools if the model emitted tool calls and budget remains; else process_postings."""
    messages = state.get("messages") or []
    calls_used = state.get("tool_calls_in_attempt", 0)
    if messages and isinstance(messages[-1], AIMessage) and getattr(messages[-1], "tool_calls", None):
        if calls_used < MAX_TOOL_CALLS_PER_ATTEMPT:
            return "tools"
    return "process_postings"


def route_after_process(state: ScoutState) -> str | list[Send]:
    """Broaden if too few postings and retries < 2; otherwise fan out analyse_batch via Send."""
    postings = state.get("postings") or []
    retry_count = state.get("retry_count", 0)

    if len(postings) < MIN_RELEVANT_POSTINGS and retry_count < MAX_BROADEN_RETRIES:
        return "broaden_search"

    if not postings:
        return "aggregate"

    batches = [
        postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)
    ]
    return [
        Send(
            "analyse_batch",
            {
                "batch": batch,
                "request": state["request"],
                "batch_index": idx,
            },
        )
        for idx, batch in enumerate(batches)
    ]


def build_graph(checkpointer: Any = None, store: Any = None):
    """Compile and return the Talent Market Scout LangGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_with_store)
    builder.add_node("assess_request", assess_request)
    builder.add_node("ask_user", ask_user)
    builder.add_node("apply_answers", apply_answers)
    builder.add_node("plan_search", plan_search)
    builder.add_node("review_plan", review_plan)
    builder.add_node("fetch_agent", fetch_agent)
    builder.add_node("tools", tools_node)
    builder.add_node("process_postings", process_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("aggregate", aggregate)
    builder.add_node("write_brief", write_brief)
    builder.add_node("render", render_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_request")
    builder.add_conditional_edges(
        "assess_request",
        route_after_assess,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    builder.add_edge("ask_user", "apply_answers")
    builder.add_conditional_edges(
        "apply_answers",
        lambda state: "aggregate" if state.get("blocked") else "plan_search",
        ["aggregate", "plan_search"],
    )
    builder.add_edge("plan_search", "review_plan")
    builder.add_edge("review_plan", "fetch_agent")

    builder.add_conditional_edges(
        "fetch_agent",
        route_after_fetch,
        {"tools": "tools", "process_postings": "process_postings"},
    )
    builder.add_edge("tools", "fetch_agent")

    builder.add_conditional_edges(
        "process_postings",
        route_after_process,
        ["broaden_search", "analyse_batch", "aggregate"],
    )
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_edge("analyse_batch", "aggregate")
    builder.add_edge("aggregate", "write_brief")
    builder.add_edge("write_brief", "render")
    builder.add_edge("render", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=cp, store=store)
