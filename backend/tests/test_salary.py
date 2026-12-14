"""Tests for salary normalization, pay-period inference, FX conversion, and percentiles."""

from backend.scout.analysis.salary import compute_salary_stats
from backend.scout.schemas import Posting


def _p(job_id: str, s_min=None, s_max=None, predicted=False, currency="USD", desc=""):
    return Posting(
        job_id=job_id,
        title="Data Analyst",
        company="Acme",
        location="Austin, TX",
        salary_min=s_min,
        salary_max=s_max,
        salary_is_predicted=predicted,
        currency=currency,
        description=desc,
    )


def test_salary_hourly_monthly_predicted_missing_and_outliers():
    postings = [
        # 1. Hourly explicit -> 50 * 2080 = 104,000
        _p("1", 50, 50, desc="Pay is $50 per hour"),
        # 2. Monthly inferred -> 8000 * 12 = 96,000
        _p("2", 8000, 8000, desc="Monthly stipend $8000 per month"),
        # 3. Annual midpoint -> (90000 + 110000) / 2 = 100,000
        _p("3", 90000, 110000),
        # 4. Annual single bound -> 120,000
        _p("4", 120000, None),
        # 5. Annual -> 80,000
        _p("5", 80000, 80000),
        # 6. Predicted -> excluded
        _p("6", 105000, 115000, predicted=True),
        # 7. Missing -> excluded from sample, lowers disclosure share
        _p("7", None, None),
        # 8. Outlier (too low / implausible: $2) -> excluded_outlier_count = 1
        _p("8", 2, 2),
    ]

    stats, fx_notes = compute_salary_stats(postings, target_currency="USD")

    assert fx_notes == []
    assert stats.sample_size == 5
    assert stats.excluded_predicted_count == 1
    assert stats.excluded_outlier_count == 1
    assert stats.band_available is True
    # Sorted values: [80000, 96000, 100000, 104000, 120000]
    assert stats.median == 100000.0
    assert stats.p25 == 96000.0
    assert stats.p75 == 104000.0
    assert stats.disclosure_share == round(6 / 8, 4)
    assert stats.usable_share == round(5 / 8, 4)


def test_salary_fewer_than_5_omits_band_and_converts_fx():
    postings = [
        _p("1", 1000000, 1400000, currency="INR"),  # midpoint 1.2M INR
        _p("2", 800000, 1000000, currency="INR"),
    ]
    stats, fx_notes = compute_salary_stats(postings, target_currency="USD")

    assert stats.sample_size == 2
    assert stats.band_available is False
    assert stats.median is None
    assert stats.p25 is None
    assert stats.p75 is None
    assert len(fx_notes) == 1
    assert "INR" in fx_notes[0] and "USD" in fx_notes[0]
