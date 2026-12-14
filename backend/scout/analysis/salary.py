"""Deterministic salary normalization, pay-period inference, FX conversion, and percentiles."""

from __future__ import annotations

import re

from ..config import FX_RATES_DATE, FX_RATES_TO_USD, PLAUSIBLE_SALARY_RANGES
from ..schemas import Posting, SalaryStats

_HOURLY_RE = re.compile(r"(\bper\s+hour\b|\bhourly\b|/hr\b|\bp/h\b|\bper\s+hr\b)", re.IGNORECASE)
_MONTHLY_RE = re.compile(r"(\bper\s+month\b|\bmonthly\b|/mo\b|\bp/m\b|\bper\s+mth\b)", re.IGNORECASE)
_ANNUAL_RE = re.compile(r"(\bper\s+annum\b|\bannually\b|/yr\b|\bp\.?a\.?\b|\blpa\b)", re.IGNORECASE)


def _infer_pay_period(
    amount: float,
    currency: str,
    description: str,
    title: str,
) -> str | None:
    """Infer whether a raw salary figure is 'hourly', 'monthly', 'annual', or None (implausible)."""
    ranges = PLAUSIBLE_SALARY_RANGES.get(currency, PLAUSIBLE_SALARY_RANGES["USD"])
    hr_min, hr_max = ranges["hourly"]
    mo_min, mo_max = ranges["monthly"]
    ann_min, ann_max = ranges["annual"]

    text = f"{title} {description}"
    if _HOURLY_RE.search(text) and hr_min <= amount <= hr_max:
        return "hourly"
    if _MONTHLY_RE.search(text) and mo_min <= amount <= mo_max:
        return "monthly"
    if _ANNUAL_RE.search(text) and ann_min <= amount <= ann_max:
        return "annual"

    # Fallback to country/currency-specific plausible ranges
    if ann_min <= amount <= ann_max:
        return "annual"
    if hr_min <= amount <= hr_max:
        return "hourly"
    if mo_min <= amount <= mo_max:
        return "monthly"
    return None


def _convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    if from_currency == to_currency:
        return amount
    from_rate = FX_RATES_TO_USD.get(from_currency)
    to_rate = FX_RATES_TO_USD.get(to_currency)
    if not from_rate or not to_rate:
        raise ValueError("Unsupported currency conversion")
    usd_amount = amount * from_rate
    return usd_amount / to_rate


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) on a non-empty sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, n - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def compute_salary_stats(
    postings: list[Posting],
    target_currency: str,
) -> tuple[SalaryStats, list[str]]:
    """Compute salary statistics from postings, excluding predicted and implausible values.

    Returns:
        Tuple of (SalaryStats, fx_assumptions).
    """
    total = len(postings)
    disclosed = 0
    excluded_predicted = 0
    excluded_outlier = 0
    annual_values: list[float] = []
    supporting_ids: list[str] = []
    fx_used: set[tuple[str, str]] = set()
    period_conversions = {"hourly": 0, "monthly": 0}
    notes: list[str] = []

    for posting in postings:
        if posting.salary_is_predicted:
            excluded_predicted += 1
            continue

        s_min = posting.salary_min
        s_max = posting.salary_max
        if s_min is None and s_max is None:
            continue
        disclosed += 1
        if posting.currency not in FX_RATES_TO_USD or target_currency not in FX_RATES_TO_USD:
            notes.append(f"Excluded unsupported conversion {posting.currency} to {target_currency}.")
            continue
        if s_min is not None and s_max is not None:
            midpoint = (s_min + s_max) / 2.0
        else:
            midpoint = s_min if s_min is not None else float(s_max)  # type: ignore[arg-type]

        if midpoint <= 0:
            excluded_outlier += 1
            continue

        period = _infer_pay_period(
            midpoint,
            posting.currency,
            posting.description,
            posting.title,
        )
        if period is None:
            excluded_outlier += 1
            continue

        if period == "hourly":
            annual = midpoint * 2080.0
            period_conversions["hourly"] += 1
        elif period == "monthly":
            annual = midpoint * 12.0
            period_conversions["monthly"] += 1
        else:
            annual = midpoint

        if posting.currency != target_currency:
            fx_used.add((posting.currency, target_currency))
            annual = _convert_currency(annual, posting.currency, target_currency)

        annual_values.append(round(annual, 2))
        supporting_ids.append(posting.job_id)

    sample_size = len(annual_values)
    usable_share = round(sample_size / total, 4) if total else 0.0
    disclosure_share = round(disclosed / total, 4) if total > 0 else 0.0

    fx_assumptions: list[str] = []
    for src, dst in sorted(fx_used):
        src_rate = FX_RATES_TO_USD.get(src, 1.0)
        dst_rate = FX_RATES_TO_USD.get(dst, 1.0)
        effective_rate = src_rate / dst_rate
        msg = (
            f"Converted {src} salaries to {dst} using dated FX rate {effective_rate:.4f} "
            f"(table date {FX_RATES_DATE})."
        )
        fx_assumptions.append(msg)
        notes.append(msg)

    if period_conversions["hourly"] > 0:
        notes.append(
            f"Inferred and annualized {period_conversions['hourly']} hourly salary listing(s) at 2,080 hours/year."
        )
    if period_conversions["monthly"] > 0:
        notes.append(
            f"Inferred and annualized {period_conversions['monthly']} monthly salary listing(s) at 12 months/year."
        )
    if excluded_predicted > 0:
        notes.append(f"Excluded {excluded_predicted} Adzuna-predicted salary estimate(s).")
    if excluded_outlier > 0:
        notes.append(f"Excluded {excluded_outlier} implausible salary outlier(s).")

    band_available = sample_size >= 5
    if sample_size >= 30 and usable_share >= 0.50:
        sal_confidence = "High"
    elif sample_size >= 10:
        sal_confidence = "Medium"
    else:
        sal_confidence = "Low"

    if band_available:
        sorted_vals = sorted(annual_values)
        median = round(_percentile(sorted_vals, 50), 2)
        p25 = round(_percentile(sorted_vals, 25), 2)
        p75 = round(_percentile(sorted_vals, 75), 2)
    else:
        median = p25 = p75 = None
        if total > 0:
            notes.append(
                f"Fewer than 5 disclosed non-predicted salaries ({sample_size}); salary band omitted."
            )

    stats = SalaryStats(
        currency=target_currency,
        sample_size=sample_size,
        disclosed_count=disclosed,
        annual_by_id=dict(zip(supporting_ids, annual_values)),
        usable_share=usable_share,
        disclosure_share=disclosure_share,
        excluded_predicted_count=excluded_predicted,
        excluded_outlier_count=excluded_outlier,
        median=median,
        p25=p25,
        p75=p75,
        band_available=band_available,
        confidence=sal_confidence,
        supporting_posting_ids=supporting_ids,
        notes=notes,
    )
    return stats, fx_assumptions
