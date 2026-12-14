"""Render MarketBrief to JSON and Markdown files."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..config import OUTPUT_DIR
from ..schemas import MarketBrief


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned or "market_brief"


def render_markdown(brief: MarketBrief) -> str:
    """Format a MarketBrief as a readable, evidence-backed Markdown report."""
    req = brief.request
    stats = brief.stats
    sal = stats.salary

    outlook_line = f"{stats.outlook} (score {stats.outlook_score}/3)"
    if not stats.outlook:
        outlook_line = "Unrated"
    if brief.outlook_one_line_reason:
        outlook_line = f"{outlook_line} — {brief.outlook_one_line_reason}"

    lines: list[str] = [
        f"# Talent Market Brief: {req.role} — {req.location or req.country_code.upper()}",
        "",
        f"- **Run status:** {brief.status}",
        f"- **Data as of:** {brief.generated_at}",
        f"- **Seniority:** {req.seniority} | **Work Mode:** {req.work_mode} | **Currency:** {sal.currency}",
        f"- **Overall Confidence:** {stats.confidence} ({stats.confidence_reason})",
        f"- **Hiring Outlook (Demand Proxy):** {outlook_line}",
        f"- **Sample:** {stats.total_unique_postings} unique relevant postings "
        f"(from {stats.total_raw_postings} raw fetched; {stats.total_analysed_postings} analysed; "
        f"{stats.distinct_employers} distinct employers)",
        "",
        "## Executive Summary",
        brief.executive_summary,
        "",
        f"## Demand & Volume (Confidence: {stats.demand_confidence}, n={stats.total_unique_postings})",
        "",
        f"- **Recency:** {stats.recency_last_7_days} posted in last 7 days | "
        f"{stats.recency_8_to_30_days} in 8–30 days | {stats.recency_over_30_days} older than 30 days "
        f"| {stats.recency_unknown} dates unknown",
        f"- **Largest single in-scope API query:** {stats.total_adzuna_matches} matches before filtering (queries overlap)",
        f"- **Distinct Employers:** {stats.distinct_employers}",
        "",
    ]

    if stats.top_employers:
        lines.append("| Top Hiring Employer | Postings |")
        lines.append("| --- | ---: |")
        for emp in stats.top_employers[:10]:
            lines.append(f"| {emp.company} | {emp.count} |")
        lines.append("")

    lines.append("## Top Skills (Mentioned in Title or Snippet)")
    lines.append("")

    if stats.top_skills:
        lines.append("| Skill | Postings | Share | Confidence |")
        lines.append("| --- | ---: | ---: | --- |")
        for sk in stats.top_skills:
            lines.append(
                f"| {sk.skill} | {sk.count} | {sk.share:.1%} | {sk.confidence} |"
            )
        lines.append("")
    else:
        lines.append("_No skill mentions extracted from available postings._")
        lines.append("")

    lines.append(brief.skill_insights)
    lines.append("")
    lines.append(f"## Compensation (Confidence: {sal.confidence}, n={sal.sample_size})")
    lines.append("")
    lines.append(
        f"- **Disclosed Non-Predicted Salaries:** {sal.disclosed_count} "
        f"({sal.disclosure_share:.1%} disclosure share). Usable: {sal.sample_size} ({sal.usable_share:.1%})"
    )
    lines.append(
        f"- **Excluded Predicted Estimates:** {sal.excluded_predicted_count} | "
        f"**Excluded Outliers:** {sal.excluded_outlier_count}"
    )
    if sal.band_available and sal.median is not None:
        lines.append(
            f"- **Annualized Band ({sal.currency}):** "
            f"P25 `{sal.p25:,.0f}` | Median `{sal.median:,.0f}` | P75 `{sal.p75:,.0f}`"
        )
    else:
        lines.append(
            f"- **Annualized Band ({sal.currency}):** Not reported (fewer than 5 non-predicted disclosed salaries)."
        )
    lines.append("")
    lines.append(brief.compensation_insights)
    lines.extend(f"- {note}" for note in sal.notes)
    national = stats.nationwide_salary
    if national:
        lines.extend(["", "## National comparison", "",
                      f"{stats.nationwide_count} additional national postings excluded from local results. "
                      f"Usable salaries: {national.sample_size} ({national.confidence} confidence)."])
        if national.band_available:
            lines.append(f"Annual national P25–P75: {national.currency} {national.p25:,.2f}–{national.p75:,.2f}.")
        lines.extend(f"- {note}" for note in national.notes)
    lines.append("")
    lines.append("## Market Outlook & Demand Signals")
    lines.append("")
    for sig in stats.outlook_signals:
        lines.append(f"- {sig}")
    lines.append("")
    lines.append(brief.market_outlook_rationale)
    lines.append("")
    lines.append("## Recommendations")
    lines.append("")
    if brief.suggested_job_title:
        lines.append(f"- **Suggested Job Title:** {brief.suggested_job_title}")
    if brief.salary_band_recommendation:
        lines.append(f"- **Recommended Salary Band:** {brief.salary_band_recommendation}")
    if brief.lead_skills:
        lines.append(f"- **Lead Skills for Job Description:** {', '.join(brief.lead_skills)}")
    for rec in brief.recommendations:
        lines.append(f"- {rec}")
    lines.append("")

    lines.append("## Run Notes & Assumptions")
    lines.append("")
    lines.append(
        f"- **Postings Analysed:** {stats.total_analysed_postings} of {stats.total_unique_postings} unique "
        f"({stats.total_raw_postings} raw fetched, {stats.skipped_postings} skipped)"
    )
    if brief.questions_asked:
        for i, q in enumerate(brief.questions_asked):
            ans = brief.answers_given[i] if i < len(brief.answers_given) else "(no answer)"
            lines.append(f"- **Q:** {q} — **A:** {ans}")
    for item in brief.assumptions:
        lines.append(f"- {item}")
    lines.append("")

    if brief.limitations:
        lines.append("## Known Limitations")
        lines.append("")
        for item in brief.limitations:
            lines.append(f"- {item}")
        lines.append("")

    if brief.errors:
        lines.append("## Warnings / Errors Encountered")
        lines.append("")
        for err in brief.errors:
            lines.append(f"- {err}")
        lines.append("")

    lines.append("---")
    lines.append(f"Attribution: [{brief.attribution}](https://www.adzuna.com/)")
    lines.append("")
    return "\n".join(lines)


def save_brief(brief: MarketBrief, output_dir: Path = OUTPUT_DIR, prefix: str | None = None) -> dict[str, str]:
    """Save MarketBrief as both JSON and Markdown files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    from uuid import uuid4
    stem = prefix or _slugify(f"{brief.request.role}_{brief.request.location or brief.request.country_code}")[:90] + "_" + uuid4().hex[:12]
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"

    json_path.write_text(
        json.dumps(brief.model_dump(), indent=2),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(brief), encoding="utf-8")

    return {"json": str(json_path), "markdown": str(md_path)}
