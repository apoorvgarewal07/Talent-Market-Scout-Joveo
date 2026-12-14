"""Checks for market accuracy, robustness and evidence integrity."""
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from backend.scout.analysis.confidence import compute_outlook
from backend.scout.analysis.skills import aggregate_skills
from backend.scout.graph import build_graph
from backend.scout.nodes import analyse, brief, clarify, search
from backend.scout.schemas import (
    BatchAnalysisLLMOutput, BatchResult, HiringRequest, Posting, RelevanceFilterResult, SearchPlan,
)


def test_distinct_posting_ids_across_case_and_punctuation():
    ids = list("abcdef")
    batch = BatchResult(batch_index=0, posting_ids=ids, extracted=[
        {"posting_id": i, "skills": ["Data Science", "data-science", "DATA  SCIENCE."]}
        for i in ids
    ])
    skill, = aggregate_skills([batch], 6)
    assert (skill.skill, skill.count, skill.confidence) == ("Data Science", 6, "Medium")


@pytest.mark.parametrize("n,fresh,dated,employers,expected", [
    (0, 0, 0, 0, None), (2, 0, 2, 1, "Competitive"),
    (30, 0, 0, 4, "Competitive"), (30, 4, 30, 4, "Favourable"),
    (60, 22, 60, 24, "Hard to fill"),
])
def test_outlook(n, fresh, dated, employers, expected):
    assert compute_outlook(n, fresh, dated, employers)[0] == expected


def test_profile_isolation_and_explicit_override():
    store = InMemoryStore()
    store.put(("preferences", "one"), "hiring_defaults", {"currency": "EUR"})
    def currency(profile, text):
        return clarify.intake({"request": HiringRequest(raw_query=text),
                               "profile_id": profile}, store)["request"].currency
    assert currency("one", "Data Analyst in Bangalore") == "EUR"
    assert currency("two", "Data Analyst in Bangalore") == "INR"
    assert currency("one", "Data Analyst in Bangalore, pay in USD") == "USD"


def test_compiled_graph_loads_the_current_profile(monkeypatch):
    store = InMemoryStore()
    store.put(("preferences", "one"), "hiring_defaults", {"currency": "EUR"})
    monkeypatch.setattr(clarify, "get_llm", Mock(side_effect=TimeoutError))
    graph = build_graph(store=store)
    for profile, expected in [("one", "EUR"), ("two", "USD")]:
        result = graph.invoke(
            {"profile_id": profile, "request": HiringRequest(raw_query="Engineer, Texas")},
            config={"configurable": {"thread_id": profile}},
        )
        assert result["__interrupt__"]
        assert result["request"].currency == expected


def test_partial_response_retained_on_retry_failure(monkeypatch):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = [
        BatchAnalysisLLMOutput(items=[{"posting_id": "1", "skills": ["SQL"]},
                                      {"posting_id": "foreign", "skills": ["Java"]}]),
        TimeoutError(),
    ]
    monkeypatch.setattr(analyse, "get_llm", lambda **kw: llm)
    postings = [Posting(job_id=str(i), title="Analyst") for i in range(3)]
    results = analyse.analyse_batch({"batch": postings})
    stats = brief.aggregate({"request": HiringRequest(raw_query="Analyst"),
                             "postings": postings, **results})["stats"]
    assert stats.total_analysed_postings == 1 and stats.skipped_postings == 2
    assert stats.recency_unknown == 3
    assert [(s.skill, s.share) for s in stats.top_skills] == [("SQL", 1)]


def test_separate_national_benchmark_and_posting_decisions(monkeypatch):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = RelevanceFilterResult()
    monkeypatch.setattr(search, "get_llm", lambda **kw: llm)
    local = Posting(job_id="1", title="Analyst", company="Local", location="Austin", salary_min=100000)
    national = Posting(job_id="2", title="Analyst", company="Other", salary_min=200000)
    tool = Mock()
    tool.func.return_value = ("ok", {"postings": [national], "total_matches": 900})
    monkeypatch.setattr(search, "search_jobs", tool)
    state = {"request": HiringRequest(raw_query="Analyst", location="Austin"),
             "retry_count": 2, "plan": SearchPlan(title_variants=["Analyst"]),
             "messages": [AIMessage(content="", tool_calls=[{
                 "id": "c", "name": "search_jobs", "args": {"what": "Analyst"}
             }])]}
    result = search.tools_node(state)
    assert result["total_adzuna_matches"] == 0
    state["raw_postings"] = [local, local.model_copy(), *result["raw_postings"]]
    state.update(search.process_postings(state))
    state.update(brief.aggregate(state))
    report = brief.write_brief(state)["brief"]
    assert report.stats.salary.annual_by_id == {"1": 100000}
    assert report.stats.nationwide_salary.annual_by_id == {"2": 200000}
    assert report.stats.total_unique_postings == 1
    assert [r.decision for r in report.evidence] == ["in scope", "duplicate", "national benchmark only"]


def test_location_matches_administrative_areas():
    nearby = Posting(job_id="n", title="Engineer", location="Frisco, Collin County", areas=["US", "Texas", "Frisco"])
    assert search.in_market(nearby, "Texas")
    assert not search.in_market(nearby, "Austin, Texas")
    assert not search.in_market(Posting(job_id="x", title="Engineer"), "Austin")
    assert search.in_market(Posting(job_id="y", title="Analyst", areas=["India", "Bangalore"]), "Bengaluru")


def test_plan_validation_reprompts(monkeypatch):
    pause = Mock(side_effect=[{"title_variants": []}, {"date_range_days": -1},
                              {"country_code": "zz"}, {"target_count": 42}])
    monkeypatch.setattr(search, "interrupt", pause)
    result = search.review_plan({"plan": SearchPlan(title_variants=["Analyst"]),
                                 "request": HiringRequest(raw_query="Analyst"), "require_plan_review": True})
    assert pause.call_count == 4 and result["plan"].target_count == 42


def test_vague_answers_and_assessment_failure(monkeypatch):
    monkeypatch.setattr(clarify, "_invoke_structured", Mock(side_effect=TimeoutError))
    assessed = clarify.assess_request({"request": HiringRequest(raw_query="Engineer")})
    assert not assessed["is_clear"]
    pause = Mock(side_effect=[["anything", "Austin"], ["Civil engineer"]])
    monkeypatch.setattr(clarify, "interrupt", pause)
    result = clarify.ask_user(assessed)
    assert result["answers"] == ["Civil engineer", "Austin"]
    assert len(pause.call_args.args[0]) == 1
    assert "vague" in result["assumptions"][0]


def test_model_outage_and_empty_search_are_distinct(monkeypatch):
    monkeypatch.setattr(search, "get_llm", Mock(side_effect=TimeoutError))
    failed = search.fetch_agent({"plan": SearchPlan(title_variants=["Analyst"])})
    state = {"request": HiringRequest(raw_query="Analyst")}
    state.update(brief.aggregate(state))
    report = brief.write_brief({**state, **failed})["brief"]
    assert report.status == "unavailable" and report.stats.outlook is None
    assert brief.write_brief({**state, "successful_searches": 1})["brief"].status == "no_results"


def test_sqlite_reopen_followup_and_review_then_outage(tmp_path, monkeypatch):
    """Simulate separate Streamlit reruns. No model or external API is called."""
    monkeypatch.setattr(clarify, "get_llm", Mock(side_effect=TimeoutError))
    monkeypatch.setattr(search, "get_llm", Mock(side_effect=TimeoutError))
    monkeypatch.setattr(brief, "save_brief", lambda report: {})
    def invoke(payload):
        with SqliteSaver.from_conn_string(str(tmp_path / "runs.db")) as saver:
            return build_graph(checkpointer=saver).invoke(
                payload, {"configurable": {"thread_id": "same"}, "recursion_limit": 100}
            )
    paused = invoke({"request": HiringRequest(raw_query="Engineer, Texas"), "require_plan_review": True})
    assert len(paused["__interrupt__"][0].value) == 2
    follow = invoke(Command(resume=["anything", "Austin, Texas"]))
    assert len(follow["__interrupt__"][0].value) == 1
    plan = invoke(Command(resume=["Backend Engineer"]))
    assert plan["__interrupt__"][0].value["plan"]["location"] == "Austin, Texas"
    invalid = invoke(Command(resume={"date_range_days": 0}))
    assert invalid["__interrupt__"][0].value["error"]
    result = invoke(Command(resume={"date_range_days": 45}))
    assert result["brief"].status == "unavailable"
    assert result["brief"].request.role == "Backend Engineer"
    assert result["retry_count"] == 2
