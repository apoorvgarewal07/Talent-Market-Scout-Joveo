"""Aggregation, brief generation, and JSON/Markdown rendering nodes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..config import MIN_RELEVANT_POSTINGS
from .search import in_market
from ..analysis.dedupe import deduplicate_postings
from ..analysis.salary import compute_salary_stats
from ..analysis.skills import normalize_skill_name
from ..analysis.stats import compute_market_stats
from ..output.render import save_brief
from ..schemas import BatchResult, EvidenceRow, MarketBrief
from ..state import ScoutState

DEFAULT_LIMITATIONS = [
    "Adzuna search returns title and short description snippets only; skill counts reflect mentions in title or snippet and are capped at Medium confidence.",
    "Postings measure hiring demand, not candidate supply; the market outlook is a demand-only proxy.",
    "Adzuna does not provide an explicit pay-period field; hourly and monthly salaries are inferred from text cues and currency-specific plausible ranges.",
    "Deduplication uses ID, normalized (title, company, city), and snippet similarity, so some cross-posted listings may remain.",
]


def aggregate(state: ScoutState) -> dict[str, Any]:
    """Merge parallel batch results and compute all deterministic MarketStats."""
    req = state["request"]
    raw_count = len(state.get("raw_postings") or [])
    postings = list(state.get("postings") or [])
    raw_batches = list(state.get("batch_results") or [])
    batch_results = [
        b if isinstance(b, BatchResult) else BatchResult(**b) for b in raw_batches
    ]
    assumptions = list(state.get("assumptions") or [])
    total_matches = int(state.get("total_adzuna_matches") or 0)

    stats, fx_assumptions = compute_market_stats(
        raw_count=raw_count,
        postings=postings,
        batch_results=batch_results,
        target_currency=req.currency,
        total_adzuna_matches=total_matches,
        assumptions=assumptions,
        now=datetime.fromisoformat(state["as_of"]) if state.get("as_of") else None,
    )
    national = state.get("nationwide", [])
    stats.nationwide_count = len(national)
    if national:
        stats.nationwide_salary, _ = compute_salary_stats(national, req.currency)
    if state.get("errors") and stats.confidence == "High":
        stats.confidence = "Medium"
        stats.confidence_reason = "Some steps required a fallback. Review run notes."
    fx_assumptions.extend(state.get("search_notes", []))
    if not state.get("blocked") and len(postings) < MIN_RELEVANT_POSTINGS:
        fx_assumptions.append(
            f"Only {len(postings)} relevant results in scope after {state.get('retry_count', 0)} "
            f"broadening attempts (minimum {MIN_RELEVANT_POSTINGS})."
        )

    return {
        "stats": stats,
        "assumptions": fx_assumptions,
    }


def evidence_rows(state: ScoutState) -> list[EvidenceRow]:
    """Retain every returned row, including duplicate occurrences of an ID."""
    local = {p.job_id for p in state.get("postings", [])}
    national = {p.job_id for p in state.get("nationwide", [])}
    raw = state.get("raw_postings", [])
    eligible = [p for p in raw if p.nationwide_expansion or in_market(p, state["request"].location)]
    unique, _ = deduplicate_postings(eligible)
    retained = {id(p) for p in unique}
    skills: dict[str, set[str]] = {}
    for result in state.get("batch_results", []):
        batch = BatchResult.model_validate(result)
        if not batch.failed:
            for item in batch.extracted:
                if item.posting_id in batch.posting_ids:
                    skills.setdefault(item.posting_id, set()).update(
                        normalize_skill_name(skill) for skill in item.skills if skill.strip()
                    )
    rows = []
    for p in raw:
        extracted = None
        if not p.nationwide_expansion and not in_market(p, state["request"].location):
            decision = "outside or unverified location"
        elif id(p) not in retained:
            decision = "duplicate"
        elif p.job_id in national:
            decision = "national benchmark only"
        elif p.job_id in local:
            decision = "in scope"
            if p.job_id in skills:
                extracted = sorted(skills[p.job_id])
        else:
            decision = "off target"
        link = p.url.partition("?")[0] if p.url else None
        rows.append(EvidenceRow(posting=p.model_copy(update={"description": "", "url": link}),
                                decision=decision, skills=extracted))
    return rows


def salary_band(salary):
    if not salary.band_available:
        return "Unavailable (fewer than five usable salaries)"
    return f"{salary.currency} {salary.p25:,.2f}–{salary.p75:,.2f} per year"


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Render all claims from typed evidence so prose cannot change a statistic."""
    req, stats = state["request"], state["stats"]
    n = stats.total_unique_postings
    sal = stats.salary
    errors = list(state.get("errors", []))
    scope = req.location or req.country_code.upper()
    skills = [s.skill for s in stats.top_skills[:5] if s.confidence == "Medium"] or [s.skill for s in stats.top_skills[:3]]
    assumptions = list(state.get("assumptions", []))
    if req.seniority == "mid-level" and "mid" not in req.raw_query.lower() and not any("seniority" in s.lower() for s in assumptions):
        assumptions.append("Mid-level seniority was used as the default.")
    if not req.currency_explicit:
        assumptions.append(f"Used the market currency {req.currency}.")
    if req.work_mode == "any":
        assumptions.append("Included all work arrangements.")
    else:
        assumptions.append("Work arrangement is a search preference. Some ads omit eligibility details.")
    if n:
        status = "partial" if errors or stats.skipped_postings or n < MIN_RELEVANT_POSTINGS else "complete"
        summary = (f"The {req.role} search in {scope} found {n} distinct postings across "
                   f"{stats.distinct_employers} identified employers. "
                   f"{stats.recency_last_7_days} postings appeared in the past week.")
        if skills:
            lead = stats.top_skills[0]
            summary += f" {lead.skill} appeared in {lead.count} of {stats.total_analysed_postings} analysed postings."
        reason = f"{n} relevant ads, {stats.distinct_employers} employers and {stats.recency_last_7_days} new ads in the past week."
        if stats.outlook_signals and "Limited evidence" in stats.outlook_signals[-1]:
            reason = stats.outlook_signals[-1]
        recommendations = [
            "Confirm the most frequent skills with the hiring manager before making them requirements."
            if skills else "Review full job descriptions before setting skill requirements.",
            "Use the middle half of disclosed pay as a starting point for the offer."
            if sal.band_available else "Confirm compensation against a local benchmark before advertising.",
        ]
    else:
        unavailable = not state.get("successful_searches") or bool(errors)
        status = "unavailable" if unavailable else "no_results"
        summary = (f"Insufficient data for {req.role} in {scope}. " +
                   ("Search or analysis was incomplete, so demand is unknown." if unavailable else
                    "The completed searches returned no relevant postings in scope."))
        reason = "No in-scope evidence to rate hiring conditions."
        if state.get("blocked"):
            summary = "This location is outside the supported markets. No search was performed."
            reason = "Location could not be verified."
        recommendations = [errors[-1] if state.get("blocked") else
                           "Retry the search when the service is available." if unavailable else
                           "Review alternative titles or choose a wider location."]
    pay = (f"{sal.disclosed_count} of {n} ads disclosed pay and {sal.sample_size} were usable. "
           if n else "No in-scope pay evidence. ")
    if sal.band_available:
        pay += f"Median annual pay was {sal.currency} {sal.median:,.2f}."
    else:
        pay += "There is too little evidence to recommend a pay range."
    brief = MarketBrief(
        request=req, stats=stats, status=status, executive_summary=summary,
        skill_insights=(f"Mentions are counted once per ad across {stats.total_analysed_postings} analysed postings. "
                        f"Skill extraction skipped {stats.skipped_postings}."),
        compensation_insights=pay, outlook_one_line_reason=reason,
        market_outlook_rationale="Employer advertisements measure demand. Candidate availability remains unknown.",
        suggested_job_title=req.role, salary_band_recommendation=salary_band(sal),
        lead_skills=skills, recommendations=recommendations,
        questions_asked=state.get("questions", []), answers_given=state.get("answers", []),
        assumptions=list(dict.fromkeys(assumptions)), limitations=DEFAULT_LIMITATIONS,
        errors=errors, evidence=evidence_rows(state),
        generated_at=state.get("as_of") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return {"brief": brief}


def render_node(state: ScoutState) -> dict[str, Any]:
    """Save the MarketBrief as JSON and Markdown."""
    paths = save_brief(state["brief"])
    return {"output_paths": paths}
