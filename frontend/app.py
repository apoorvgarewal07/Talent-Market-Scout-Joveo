"""Streamlit UI for Talent Market Scout."""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from backend.scout.config import CHECKPOINT_DB_PATH, open_store
from backend.scout.graph import build_graph
from backend.scout.output.render import render_markdown
from backend.scout.schemas import HiringRequest
from backend.scout.tools.adzuna import AdzunaAuthError

st.set_page_config(
    page_title="Talent Market Scout",
    layout="wide",
)

st.markdown(
    """
    <style>
    .scout-header {
        font-size: 2rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .scout-subtitle {
        color: #6b7280;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .scout-kicker {
        font-size: 0.75rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #6b7280;
        margin-bottom: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


if "profile_id" not in st.session_state:
    st.session_state.profile_id = str(uuid.uuid4())

CURRENCIES = ["USD", "INR", "GBP", "EUR", "CAD", "AUD", "SGD", "NZD", "ZAR"]
SENIORITIES = ["junior", "mid-level", "senior", "lead"]
WORK_MODES = ["any", "remote", "hybrid", "onsite"]


def _safe_index(options: list[str], value: str) -> int:
    return options.index(value) if value in options else 0


def _load_preferences() -> dict[str, str]:
    with open_store() as store:
        if hasattr(store, "setup"):
            store.setup()
        item = store.get(("preferences", st.session_state.profile_id), "hiring_defaults")
        if item and isinstance(item.value, dict):
            return item.value
    return {"currency": "USD", "seniority": "mid-level", "work_mode": "any"}


def _save_preferences(prefs: dict[str, str]) -> None:
    with open_store() as store:
        if hasattr(store, "setup"):
            store.setup()
        store.put(("preferences", st.session_state.profile_id), "hiring_defaults", prefs)


def _run_or_resume(payload_or_command, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}
    started = time.monotonic()
    with SqliteSaver.from_conn_string(str(CHECKPOINT_DB_PATH)) as checkpointer, open_store() as store:
        if hasattr(store, "setup"):
            store.setup()
        graph = build_graph(checkpointer=checkpointer, store=store)
        result = graph.invoke(payload_or_command, config=config)
        st.session_state.elapsed = st.session_state.get("elapsed", 0) + time.monotonic() - started
        return result


if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "graph_result" not in st.session_state:
    st.session_state.graph_result = None
if "last_error" not in st.session_state:
    st.session_state.last_error = None

with st.sidebar:
    st.markdown('<div class="scout-kicker">Preferences (SqliteStore)</div>', unsafe_allow_html=True)
    st.caption("Preferences apply to runs in this browser session.")
    current_prefs = _load_preferences()
    pref_currency = st.selectbox(
        "Default Currency",
        options=CURRENCIES,
        index=_safe_index(CURRENCIES, current_prefs.get("currency", "USD")),
    )
    pref_seniority = st.selectbox(
        "Default Seniority",
        options=SENIORITIES,
        index=_safe_index(SENIORITIES, current_prefs.get("seniority", "mid-level")),
    )
    pref_work_mode = st.selectbox(
        "Default Work Mode",
        options=WORK_MODES,
        index=_safe_index(WORK_MODES, current_prefs.get("work_mode", "any")),
    )
    if st.button("Save Preferences"):
        _save_preferences(
            {
                "currency": pref_currency,
                "seniority": pref_seniority,
                "work_mode": pref_work_mode,
            }
        )
        st.success("Preferences saved.")

    st.divider()
    require_plan_review = st.checkbox("Require Search Plan Approval", value=False)
    st.caption("Powered by [The Adzuna API](https://www.adzuna.com/)")

st.markdown('<div class="scout-header">Talent Market Scout</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="scout-subtitle">Evidence-backed hiring market intelligence from live job postings.</div>',
    unsafe_allow_html=True,
)

with st.form("scout_query_form"):
    query_input = st.text_input(
        "Hiring Request",
        placeholder="e.g. Data Analyst, Bangalore or Engineer, Texas",
    )
    submitted = st.form_submit_button("Run Market Scout", type="primary")

if submitted and query_input.strip():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.last_error = None
    st.session_state.elapsed = 0
    with st.spinner("Running market scout..."):
        try:
            st.session_state.graph_result = _run_or_resume(
                {
                    "profile_id": st.session_state.profile_id,
                    "request": HiringRequest(raw_query=query_input.strip()),
                    "require_plan_review": require_plan_review,
                },
                st.session_state.thread_id,
            )
        except AdzunaAuthError as exc:
            st.session_state.last_error = str(exc)
            st.session_state.graph_result = None

if st.session_state.last_error:
    st.error(st.session_state.last_error)

result = st.session_state.graph_result
if result and "__interrupt__" in result and result["__interrupt__"]:
    payload = result["__interrupt__"][0].value

    if isinstance(payload, list):
        st.subheader("Clarification Needed")
        with st.form("clarify_form"):
            answers = []
            for i, q in enumerate(payload):
                answers.append(st.text_input(q, key=f"{st.session_state.thread_id}_{i}_{q}"))
            resume_btn = st.form_submit_button("Submit Answers", type="primary")
        if resume_btn:
            with st.spinner("Resuming scout..."):
                try:
                    st.session_state.graph_result = _run_or_resume(
                        Command(resume=answers),
                        st.session_state.thread_id,
                    )
                    st.rerun()
                except AdzunaAuthError as exc:
                    st.error(str(exc))

    elif isinstance(payload, dict) and "plan" in payload:
        st.subheader("Approve Search Plan")
        plan_data = payload["plan"]
        if payload.get("error"):
            st.error(payload["error"])
        with st.form("plan_review_form"):
            variants_str = st.text_input(
                "Title Variants (comma-separated)",
                value=", ".join(plan_data.get("title_variants", [])),
            )
            loc_str = st.text_input("Location", value=plan_data.get("location", ""))
            days_val = st.number_input(
                "Max Days Old",
                min_value=7,
                max_value=90,
                value=int(plan_data.get("date_range_days", 30)),
            )
            target = st.number_input("Target postings", min_value=1, max_value=1000,
                                     value=int(plan_data.get("target_count", 100)))
            approve_btn = st.form_submit_button("Approve & Fetch Postings", type="primary")
        if approve_btn:
            updated_plan = {
                "title_variants": [v.strip() for v in variants_str.split(",") if v.strip()],
                "location": loc_str.strip(),
                "date_range_days": int(days_val),
                "target_count": int(target),
            }
            with st.spinner("Fetching and analysing postings..."):
                try:
                    st.session_state.graph_result = _run_or_resume(
                        Command(resume=updated_plan),
                        st.session_state.thread_id,
                    )
                    st.rerun()
                except AdzunaAuthError as exc:
                    st.error(str(exc))

elif result and result.get("brief"):
    brief = result["brief"]
    stats = brief.stats
    sal = stats.salary

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unique Postings", stats.total_unique_postings)
    col2.metric("Distinct Employers", stats.distinct_employers)
    col3.metric("Confidence", stats.confidence)
    col4.metric("Demand Outlook", stats.outlook or "Unrated")
    st.caption(f"Status · {brief.status}   |   {st.session_state.elapsed:.1f}s processing   |   "
               f"{stats.total_analysed_postings} analysed   |   {stats.skipped_postings} skipped")
    for error in brief.errors:
        st.warning(error)
    st.caption(f"Unknown dates: {stats.recency_unknown}. Largest single API query: "
               f"{stats.total_adzuna_matches} matches before filtering.")

    st.subheader("Executive Summary")
    st.write(brief.executive_summary)

    st.subheader(f"Demand & Volume (Confidence: {stats.demand_confidence}, n={stats.total_unique_postings})")
    dc1, dc2, dc3 = st.columns(3)
    dc1.metric("Last 7 Days", stats.recency_last_7_days)
    dc2.metric("8–30 Days", stats.recency_8_to_30_days)
    dc3.metric("Over 30 Days", f"{stats.recency_over_30_days} ({stats.share_older_than_30_days:.0%})")
    if stats.top_employers:
        st.dataframe(
            [{"Top Hiring Employer": e.company, "Postings": e.count} for e in stats.top_employers[:10]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Top Skills (Mentioned in Title or Snippet)")
    if stats.top_skills:
        st.dataframe(
            [
                {
                    "Skill": s.skill,
                    "Postings": s.count,
                    "Share": f"{s.share:.1%}",
                    "Confidence": s.confidence,
                }
                for s in stats.top_skills
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No skill mentions extracted.")

    if stats.top_skills:
        st.bar_chart([{"Skill": s.skill, "Mentions": s.count} for s in stats.top_skills[:8]],
                     x="Skill", y="Mentions", horizontal=True)
    st.write(brief.skill_insights)

    st.subheader(f"Compensation (Confidence: {sal.confidence}, n={sal.sample_size})")
    if sal.band_available and sal.median is not None:
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric(f"P25 ({sal.currency})", f"{sal.p25:,.0f}")
        sc2.metric(f"Median ({sal.currency})", f"{sal.median:,.0f}")
        sc3.metric(f"P75 ({sal.currency})", f"{sal.p75:,.0f}")
        sc4.metric("Disclosure Share", f"{sal.disclosure_share:.1%} (n={sal.disclosed_count})")
    else:
        st.warning(
            f"Salary band omitted: fewer than 5 non-predicted disclosed salaries (n={sal.sample_size})."
        )
    st.write(brief.compensation_insights)
    for note in sal.notes:
        st.caption(note)
    if sal.band_available:
        st.bar_chart([{"Percentile": k, "Annual salary": v} for k, v in
                      [("P25", sal.p25), ("P50", sal.median), ("P75", sal.p75)]],
                     x="Percentile", y="Annual salary")
    national = stats.nationwide_salary
    if national:
        st.info(f"Excluded {stats.nationwide_count} additional nationwide postings from local metrics. "
                f"{national.sample_size} usable salaries ({national.confidence} confidence).")
        if national.band_available:
            st.write(f"National comparison only · {national.currency} {national.p25:,.2f}–{national.p75:,.2f} per year")

    st.subheader("Market Outlook & Recommendations")
    if brief.outlook_one_line_reason:
        st.info(f"**{stats.outlook or 'Unrated'}:** {brief.outlook_one_line_reason}")
    st.write(brief.market_outlook_rationale)
    if brief.suggested_job_title:
        st.markdown(f"- **Suggested Job Title:** {brief.suggested_job_title}")
    if brief.salary_band_recommendation:
        st.markdown(f"- **Recommended Salary Band:** {brief.salary_band_recommendation}")
    if brief.lead_skills:
        st.markdown(f"- **Lead Skills for JD:** {', '.join(brief.lead_skills)}")
    for rec in brief.recommendations:
        st.markdown(f"- {rec}")

    with st.expander("Assumptions, Limitations & Q&A"):
        if brief.questions_asked:
            st.markdown("**Clarification Q&A**")
            for i, q in enumerate(brief.questions_asked):
                a = brief.answers_given[i] if i < len(brief.answers_given) else ""
                st.markdown(f"- Q: {q} → A: {a}")
        if brief.assumptions:
            st.markdown("**Assumptions**")
            for item in brief.assumptions:
                st.markdown(f"- {item}")
        if brief.limitations:
            st.markdown("**Known Limitations**")
            for item in brief.limitations:
                st.markdown(f"- {item}")

    md_text = render_markdown(brief)
    json_text = json.dumps(brief.model_dump(), indent=2)
    dl1, dl2, dl3 = st.columns(3)
    dl3.download_button("Download evidence", json.dumps([r.model_dump() for r in brief.evidence]),
                        file_name="evidence.json", mime="application/json")
    dl1.download_button("Download Markdown", md_text, file_name="market_brief.md", mime="text/markdown")
    dl2.download_button("Download JSON", json_text, file_name="market_brief.json", mime="application/json")
