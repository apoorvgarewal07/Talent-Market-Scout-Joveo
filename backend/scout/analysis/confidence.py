"""Deterministic confidence scoring and demand-only market outlook."""

from __future__ import annotations

from typing import Literal

from ..config import (
    HIGH_CONFIDENCE_MIN_COVERAGE,
    HIGH_CONFIDENCE_MIN_POSTINGS,
    MEDIUM_CONFIDENCE_MIN_POSTINGS,
    OUTLOOK_MANY_ADS_THRESHOLD,
    OUTLOOK_MANY_EMPLOYERS_THRESHOLD,
    OUTLOOK_FRESH_SHARE,
)


def compute_confidence(
    total_postings: int,
    data_coverage: float,
    vague_clarification: bool = False,
) -> tuple[Literal["Low", "Medium", "High"], str]:
    """Compute overall brief confidence from sample size and data coverage."""
    if total_postings < MEDIUM_CONFIDENCE_MIN_POSTINGS:
        return (
            "Low",
            f"Only {total_postings} relevant posting(s) found (< {MEDIUM_CONFIDENCE_MIN_POSTINGS}).",
        )

    if (
        total_postings >= HIGH_CONFIDENCE_MIN_POSTINGS
        and data_coverage >= HIGH_CONFIDENCE_MIN_COVERAGE
        and not vague_clarification
    ):
        return (
            "High",
            f"{total_postings} postings with {data_coverage:.0%} data coverage.",
        )

    reasons: list[str] = []
    if total_postings < HIGH_CONFIDENCE_MIN_POSTINGS:
        reasons.append(f"sample size {total_postings} (< {HIGH_CONFIDENCE_MIN_POSTINGS})")
    if data_coverage < HIGH_CONFIDENCE_MIN_COVERAGE:
        reasons.append(f"data coverage {data_coverage:.0%} (< {HIGH_CONFIDENCE_MIN_COVERAGE:.0%})")
    if vague_clarification:
        reasons.append("clarification remained vague")

    return ("Medium", "Medium confidence due to " + ", ".join(reasons) + ".")


def compute_outlook(
    total_postings: int, fresh: int, dated: int, distinct_employers: int,
) -> tuple[Literal["Favourable", "Competitive", "Hard to fill"] | None, int, list[str]]:
    """Score competition within the relevant sample, independent of API estimates."""
    if not total_postings:
        return None, 0, ["No relevant evidence for a hiring outlook."]
    reliable_dates = dated >= total_postings / 2
    score = sum((
        total_postings >= OUTLOOK_MANY_ADS_THRESHOLD,
        distinct_employers >= OUTLOOK_MANY_EMPLOYERS_THRESHOLD,
        reliable_dates and fresh / dated >= OUTLOOK_FRESH_SHARE,
    ))
    signals = [
        f"{total_postings} relevant postings across {distinct_employers} employers.",
        f"{fresh} of {dated} dated ads appeared in the past week." if dated else "No usable posting dates.",
    ]
    if total_postings < 10 or not reliable_dates or not distinct_employers:
        signals.append("Limited evidence. Treat Competitive as a cautious planning assumption.")
        return "Competitive", score, signals
    if score == 3:
        return "Hard to fill", score, signals
    if score == 0:
        return "Favourable", score, signals
    return "Competitive", score, signals
