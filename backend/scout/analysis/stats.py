"""Deterministic aggregation of batch results, employers, recency, salaries, skills, confidence, and outlook."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from ..schemas import BatchResult, EmployerCount, MarketStats, Posting
from .confidence import compute_confidence, compute_outlook
from .salary import compute_salary_stats
from .skills import aggregate_skills


def _compute_recency(
    postings: list[Posting],
    now: datetime | None = None,
) -> tuple[int, int, int, float]:
    """Return (last_7_days, days_8_to_30, over_30_days, share_older_than_30_days)."""
    ref_now = now or datetime.now(timezone.utc)
    d7 = d30 = dover = dated = 0
    for posting in postings:
        if not posting.created:
            continue
        try:
            iso = posting.created.replace("Z", "+00:00")
            created_dt = datetime.fromisoformat(iso)
            if created_dt.tzinfo is None:
                created_dt = created_dt.replace(tzinfo=timezone.utc)
            if created_dt > ref_now:
                continue
            age_days = (ref_now - created_dt).days
            dated += 1
            if age_days <= 7:
                d7 += 1
            elif age_days <= 30:
                d30 += 1
            else:
                dover += 1
        except ValueError:
            continue
    share_over = round(dover / dated, 4) if dated > 0 else 0.0
    return d7, d30, dover, share_over


def _compute_top_employers(postings: list[Posting], top_n: int = 10) -> tuple[int, list[EmployerCount]]:
    """Compute distinct employer count and ranked top hiring employers with posting IDs."""
    ids_by_norm: dict[str, list[str]] = defaultdict(list)
    display_by_norm: dict[str, str] = {}

    for posting in postings:
        raw_name = (posting.company or "").strip()
        if not raw_name:
            continue
        norm = raw_name.lower()
        display_by_norm.setdefault(norm, raw_name)
        ids_by_norm[norm].append(posting.job_id)

    distinct_count = len(ids_by_norm)
    ranked = sorted(
        ids_by_norm.items(),
        key=lambda kv: (-len(kv[1]), display_by_norm[kv[0]].lower()),
    )[:top_n]
    top_employers = [
        EmployerCount(
            company=display_by_norm[norm],
            count=len(pids),
            posting_ids=sorted(pids),
        )
        for norm, pids in ranked
    ]
    return distinct_count, top_employers


def compute_market_stats(
    raw_count: int,
    postings: list[Posting],
    batch_results: list[BatchResult],
    target_currency: str,
    total_adzuna_matches: int,
    assumptions: list[str] | None = None,
    now: datetime | None = None,
) -> tuple[MarketStats, list[str]]:
    """Compute all deterministic MarketStats from deduplicated postings and batch results."""
    total_unique = len(postings)
    valid_ids = {p.job_id for p in postings}
    analysed_ids: set[str] = set()
    for batch in batch_results:
        if not batch.failed:
            allowed = valid_ids.intersection(batch.posting_ids)
            analysed_ids.update(i.posting_id for i in batch.extracted if i.posting_id in allowed)
    total_analysed = len(analysed_ids)
    skipped_postings = total_unique - total_analysed

    distinct_employers, top_employers = _compute_top_employers(postings)
    d7, d30, dover, old_share = _compute_recency(postings, now)
    top_skills = aggregate_skills(batch_results, total_analysed)
    salary_stats, fx_assumptions = compute_salary_stats(postings, target_currency)

    # Per-insight demand confidence from volume of unique postings
    if total_unique >= 30:
        demand_confidence = "High"
    elif total_unique >= 10:
        demand_confidence = "Medium"
    else:
        demand_confidence = "Low"

    analysis_coverage = (total_analysed / total_unique) if total_unique > 0 else 0.0
    dated = d7 + d30 + dover
    date_coverage = dated / total_unique if total_unique else 0
    data_coverage = min(analysis_coverage, salary_stats.usable_share, date_coverage)
    if date_coverage < 0.5:
        demand_confidence = "Low"

    vague_clarification = any(
        "vague" in a.lower() or "ambiguous" in a.lower() for a in (assumptions or [])
    )
    confidence, confidence_reason = compute_confidence(
        total_postings=total_unique,
        data_coverage=data_coverage,
        vague_clarification=vague_clarification,
    )
    if total_unique and (not total_analysed or not top_skills or analysis_coverage < 0.5):
        confidence, confidence_reason = "Low", "Insufficient skill evidence."
    elif confidence == "High" and (salary_stats.confidence != "High" or skipped_postings or top_skills[0].count < 5):
        confidence, confidence_reason = "Medium", "Incomplete salary or skill evidence."
    outlook, outlook_score, outlook_signals = compute_outlook(
        total_unique, d7, dated, distinct_employers
    )

    stats = MarketStats(
        total_raw_postings=raw_count,
        total_unique_postings=total_unique,
        total_analysed_postings=total_analysed,
        skipped_postings=skipped_postings,
        distinct_employers=distinct_employers,
        top_employers=top_employers,
        total_adzuna_matches=total_adzuna_matches,
        recency_unknown=total_unique - dated,
        recency_last_7_days=d7,
        recency_8_to_30_days=d30,
        recency_over_30_days=dover,
        share_older_than_30_days=old_share,
        demand_confidence=demand_confidence,
        top_skills=top_skills,
        salary=salary_stats,
        confidence=confidence,
        confidence_reason=confidence_reason,
        outlook=outlook,
        outlook_score=outlook_score,
        outlook_signals=outlook_signals,
    )
    return stats, fx_assumptions
