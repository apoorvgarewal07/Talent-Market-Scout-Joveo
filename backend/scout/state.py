"""LangGraph state schema for Talent Market Scout."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .schemas import (
    BatchResult,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    SearchPlan,
)


class ScoutState(TypedDict, total=False):
    """Shared state passed through the Talent Market Scout graph."""

    as_of: str
    blocked: bool
    profile_id: str
    nationwide: list[Posting]
    successful_searches: Annotated[int, operator.add]
    search_notes: list[str]
    request: HiringRequest
    is_clear: bool
    questions: list[str]
    answers: list[str]
    assumptions: Annotated[list[str], operator.add]
    plan: SearchPlan
    require_plan_review: bool
    messages: Annotated[list[AnyMessage], add_messages]
    raw_postings: Annotated[list[Posting], operator.add]
    total_adzuna_matches: int
    postings: list[Posting]
    retry_count: int
    tool_calls_in_attempt: int
    errors: Annotated[list[str], operator.add]
    batch_results: Annotated[list[BatchResult], operator.add]
    stats: MarketStats
    brief: MarketBrief
    output_paths: dict[str, str]
