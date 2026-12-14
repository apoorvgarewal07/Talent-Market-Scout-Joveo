"""Tests for LangGraph routing, interrupt/resume, >200 synthetic postings batching, and failure cases."""

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, Send

from backend.scout.graph import build_graph, route_after_assess, route_after_process
from backend.scout.schemas import (
    AnswerMergeResult,
    BatchAnalysisLLMOutput,
    ClarificationAssessment,
    ExtractedPostingSkills,
    HiringRequest,
    Posting,
    RelevanceFilterResult,
    SearchPlan,
)


def _make_postings(n: int) -> list[Posting]:
    import hashlib

    return [
        Posting(
            job_id=f"job-{i}",
            title=f"Data Analyst {i}",
            company=f"Company {i % 25}",
            location="Bangalore, India",
            salary_min=900000 + (i * 1000),
            salary_max=1200000 + (i * 1000),
            salary_is_predicted=False,
            currency="INR",
            created="2026-12-01T00:00:00Z",
            description=(
                f"{hashlib.sha256(str(i).encode()).hexdigest()} "
                f"SQL Python Tableau role {i}"
            ),
        )
        for i in range(n)
    ]


def test_routing_functions_clear_unclear_too_few_and_retries_used_up():
    assert route_after_assess({"is_clear": True}) == "plan_search"
    assert route_after_assess({"is_clear": False}) == "ask_user"

    # Too few postings + retries < 2 -> broaden_search
    assert route_after_process({"postings": _make_postings(5), "retry_count": 0}) == "broaden_search"
    assert route_after_process({"postings": _make_postings(5), "retry_count": 1}) == "broaden_search"

    # Retries used up + 0 postings -> aggregate (insufficient data)
    assert route_after_process({"postings": [], "retry_count": 2}) == "aggregate"

    # Retries used up + some postings -> Send fan-out
    sends = route_after_process({"postings": _make_postings(5), "retry_count": 2, "request": HiringRequest(raw_query="x")})
    assert isinstance(sends, list) and len(sends) == 1 and isinstance(sends[0], Send)


def test_unclear_request_pauses_and_resumes_to_completion(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.scout.nodes.brief.save_brief", lambda brief: {"json": str(tmp_path / "b.json"), "markdown": str(tmp_path / "b.md")})

    def fake_assess(state):
        return {
            "is_clear": False,
            "questions": ["Which engineering discipline?", "Which city in Texas?"],
            "request": state["request"],
        }

    def fake_apply(state):
        req = state["request"]
        req.role = "Backend Software Engineer"
        req.location = "Austin, Texas"
        req.country_code = "us"
        req.currency = "USD"
        return {"request": req, "assumptions": ["Clarified role and city."]}

    def fake_plan(state):
        return {
            "plan": SearchPlan(title_variants=["Backend Software Engineer"], location="Austin", country_code="us"),
            "tool_calls_in_attempt": 0,
        }

    def fake_fetch(state):
        return {"messages": [AIMessage(content="Done fetching")]}

    def fake_process(state):
        return {"postings": _make_postings(35)}

    def fake_analyse(state):
        batch = state["batch"]
        return {
            "batch_results": [
                {
                    "batch_index": state["batch_index"],
                    "posting_ids": [p.job_id for p in batch],
                    "extracted": [{"posting_id": p.job_id, "skills": ["Python", "SQL"]} for p in batch],
                }
            ]
        }

    def fake_write(state):
        from backend.scout.nodes.brief import DEFAULT_LIMITATIONS
        from backend.scout.schemas import MarketBrief

        return {
            "brief": MarketBrief(
                request=state["request"],
                stats=state["stats"],
                executive_summary="Summary",
                skill_insights="Skills",
                compensation_insights="Comp",
                market_outlook_rationale="Outlook",
                recommendations=["Rec 1"],
                questions_asked=state.get("questions", []),
                answers_given=state.get("answers", []),
                assumptions=state.get("assumptions", []),
                limitations=DEFAULT_LIMITATIONS,
            )
        }

    monkeypatch.setattr("backend.scout.graph.assess_request", fake_assess)
    monkeypatch.setattr("backend.scout.graph.apply_answers", fake_apply)
    monkeypatch.setattr("backend.scout.graph.plan_search", fake_plan)
    monkeypatch.setattr("backend.scout.graph.fetch_agent", fake_fetch)
    monkeypatch.setattr("backend.scout.graph.process_postings", fake_process)
    monkeypatch.setattr("backend.scout.graph.analyse_batch", fake_analyse)
    monkeypatch.setattr("backend.scout.graph.write_brief", fake_write)

    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-thread-1"}}

    paused = graph.invoke({"request": HiringRequest(raw_query="Engineer, Texas")}, config=config)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value == ["Which engineering discipline?", "Which city in Texas?"]

    resumed = graph.invoke(Command(resume=["Backend", "Austin"]), config=config)
    assert "__interrupt__" not in resumed
    assert resumed["brief"].request.role == "Backend Software Engineer"
    assert resumed["brief"].stats.total_unique_postings == 35
    assert resumed["brief"].questions_asked == ["Which engineering discipline?", "Which city in Texas?"]
    assert resumed["brief"].answers_given == ["Backend", "Austin"]


def test_220_synthetic_postings_split_into_batches_and_merged_without_loss(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.scout.nodes.brief.save_brief", lambda brief: {"json": str(tmp_path / "b.json"), "markdown": str(tmp_path / "b.md")})

    postings_220 = _make_postings(220)

    class _FakeLLM:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, *args, **kwargs):
                    if schema is BatchAnalysisLLMOutput:
                        # Parse IDs from the prompt text
                        text = args[0][1].content
                        ids = [line.split("ID: ")[1].strip() for line in text.splitlines() if line.startswith("ID: ")]
                        return BatchAnalysisLLMOutput(
                            items=[ExtractedPostingSkills(posting_id=pid, skills=["SQL", "Python"]) for pid in ids]
                        )
                    if schema is ClarificationAssessment:
                        return ClarificationAssessment(is_clear=True, parsed_role="Data Analyst", parsed_location="Bangalore")
                    if schema is SearchPlan:
                        return SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
                    if schema is RelevanceFilterResult:
                        return RelevanceFilterResult(irrelevant_job_ids=[])
                    return AnswerMergeResult(role="Data Analyst", location="Bangalore")
            return _Runner()

        def bind_tools(self, tools):
            class _ToolCaller:
                def invoke(self, *args, **kwargs):
                    return AIMessage(content="Fetched")
            return _ToolCaller()

    monkeypatch.setattr("backend.scout.nodes.clarify.get_llm", lambda **kw: _FakeLLM())
    monkeypatch.setattr("backend.scout.nodes.search.get_llm", lambda **kw: _FakeLLM())
    monkeypatch.setattr("backend.scout.nodes.analyse.get_llm", lambda **kw: _FakeLLM())

    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-220"}}
    res = graph.invoke(
        {
            "request": HiringRequest(raw_query="Data Analyst, Bangalore"),
            "raw_postings": postings_220,
        },
        config=config,
    )

    stats = res["brief"].stats
    assert stats.total_unique_postings == 220
    assert stats.total_analysed_postings == 220
    assert stats.skipped_postings == 0
    assert len(res["batch_results"]) == 6  # ceil(220 / 40) = 6 batches
    by_skill = {s.skill: s for s in stats.top_skills}
    assert by_skill["SQL"].count == 220
    assert by_skill["Python"].count == 220


def test_zero_postings_produces_insufficient_data_brief(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.scout.nodes.brief.save_brief", lambda brief: {"json": str(tmp_path / "b.json"), "markdown": str(tmp_path / "b.md")})

    class _FakeLLM:
        def with_structured_output(self, schema):
            class _Runner:
                def invoke(self, *args, **kwargs):
                    if schema is ClarificationAssessment:
                        return ClarificationAssessment(is_clear=True, parsed_role="Quantum Plumber", parsed_location="Nowhere")
                    if schema is SearchPlan:
                        return SearchPlan(title_variants=["Quantum Plumber"], location="Nowhere", country_code="us")
                    return RelevanceFilterResult(irrelevant_job_ids=[])
            return _Runner()

        def bind_tools(self, tools):
            class _ToolCaller:
                def invoke(self, *args, **kwargs):
                    return AIMessage(content="No results")
            return _ToolCaller()

    monkeypatch.setattr("backend.scout.nodes.clarify.get_llm", lambda **kw: _FakeLLM())
    monkeypatch.setattr("backend.scout.nodes.search.get_llm", lambda **kw: _FakeLLM())

    graph = build_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "test-zero"}}
    res = graph.invoke({"request": HiringRequest(raw_query="Quantum Plumber, Nowhere")}, config=config)

    assert res["retry_count"] == 2
    assert res["brief"].stats.total_unique_postings == 0
    assert res["brief"].stats.outlook is None
    assert "Insufficient data" in res["brief"].executive_summary
