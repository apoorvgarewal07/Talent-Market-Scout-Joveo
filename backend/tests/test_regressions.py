"""Regression tests for country resolution, currency preferences, and auth propagation."""

from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

from backend.scout.config import resolve_country_code
from backend.scout.nodes.clarify import assess_request, intake
from backend.scout.nodes.search import tools_node
from backend.scout.schemas import ClarificationAssessment, HiringRequest, SearchPlan
from backend.scout.tools.adzuna import AdzunaAuthError


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("Austin, Texas", "us"),
        ("Berlin, Germany", "de"),
        ("Singapore", "sg"),
        ("United Kingdom", "gb"),
        ("Bangalore, India", "in"),
        ("Indianapolis, Indiana", "us"),
        ("Dublin, Ireland", "gb") if False else ("London, UK", "gb"),
    ],
)
def test_resolve_country_code_no_substring_collisions(location: str, expected: str):
    assert resolve_country_code(location, default="us") == expected


def test_currency_preference_survives_intake_and_assess_request(monkeypatch):
    store = InMemoryStore()
    store.put(("preferences", "default"), "hiring_defaults", {"currency": "EUR", "seniority": "senior"})

    state = {"request": HiringRequest(raw_query="Data Analyst, Bangalore")}
    intake_out = intake(state, store=store)
    req = intake_out["request"]
    assert req.country_code == "in"
    assert req.currency == "EUR"
    assert req.currency_explicit is True

    class _FakeLLM:
        def with_structured_output(self, schema):
            class _R:
                def invoke(self, *args, **kwargs):
                    return ClarificationAssessment(
                        is_clear=True,
                        parsed_role="Data Analyst",
                        parsed_location="Bangalore, India",
                    )
            return _R()

    monkeypatch.setattr("backend.scout.nodes.clarify.get_llm", lambda **kw: _FakeLLM())
    assess_out = assess_request({"request": req})
    assert assess_out["request"].currency == "EUR"
    assert assess_out["request"].country_code == "in"


def test_tools_node_propagates_adzuna_auth_error(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call-1",
                "name": "search_jobs",
                "args": {"what": "Data Analyst", "where": "Bangalore", "max_days_old": 30, "page": 1},
            }
        ],
    )
    state = {
        "messages": [ai_msg],
        "plan": SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in"),
    }
    with patch("backend.scout.tools.adzuna.fetch_adzuna_page", side_effect=AdzunaAuthError("Bad key")):
        with pytest.raises(AdzunaAuthError):
            tools_node(state)


def test_fetch_agent_persists_leading_human_message_for_gemini_turn_order(monkeypatch):
    from langchain_core.messages import HumanMessage

    from backend.scout.nodes.search import fetch_agent

    class _FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            # Gemini requires the first non-system turn to be a HumanMessage
            assert isinstance(msgs[1], HumanMessage)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc-1",
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "where": "Bangalore", "max_days_old": 30, "page": 1},
                    }
                ],
            )

    monkeypatch.setattr("backend.scout.nodes.search.get_llm", lambda **kw: _FakeToolLLM())
    out = fetch_agent(
        {
            "plan": SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in"),
            "messages": [],
            "tool_calls_in_attempt": 0,
        }
    )
    assert len(out["messages"]) == 2
    assert isinstance(out["messages"][0], HumanMessage)
    assert isinstance(out["messages"][1], AIMessage)


def test_stats_include_top_employers_recency_and_per_insight_confidence():
    from datetime import datetime, timedelta, timezone

    from backend.scout.analysis.stats import compute_market_stats
    from backend.scout.output.render import render_markdown
    from backend.scout.schemas import MarketBrief, Posting

    now = datetime.now(timezone.utc)
    postings = [
        Posting(
            job_id="p1",
            title="Data Analyst",
            company="Acme Corp",
            location="Bangalore",
            salary_min=1000000,
            salary_max=1200000,
            currency="INR",
            created=(now - timedelta(days=2)).isoformat(),
        ),
        Posting(
            job_id="p2",
            title="Data Analyst",
            company="Acme Corp",
            location="Bangalore",
            created=(now - timedelta(days=15)).isoformat(),
        ),
        Posting(
            job_id="p3",
            title="Data Analyst",
            company="Beta Inc",
            location="Bangalore",
            created=(now - timedelta(days=45)).isoformat(),
        ),
    ]
    stats, _ = compute_market_stats(3, postings, [], "INR", 120)
    assert stats.top_employers[0].company == "Acme Corp"
    assert stats.top_employers[0].count == 2
    assert stats.recency_last_7_days == 1
    assert stats.recency_8_to_30_days == 1
    assert stats.recency_over_30_days == 1
    assert stats.demand_confidence == "Low"
    assert stats.salary.confidence == "Low"

    brief = MarketBrief(
        request=HiringRequest(raw_query="Data Analyst, Bangalore", role="Data Analyst", location="Bangalore", currency="INR"),
        stats=stats,
        executive_summary="Summary.",
        skill_insights="Skills.",
        compensation_insights="Comp.",
        outlook_one_line_reason="Low volume role.",
        market_outlook_rationale="Rationale.",
        suggested_job_title="Data Analyst",
        salary_band_recommendation="Omitted (<5 disclosed).",
        lead_skills=["SQL"],
    )
    md = render_markdown(brief)
    assert "Top Hiring Employer" in md
    assert "Acme Corp" in md
    assert "Postings Analysed:" in md
    assert "Suggested Job Title:" in md
    assert "Low volume role." in md
