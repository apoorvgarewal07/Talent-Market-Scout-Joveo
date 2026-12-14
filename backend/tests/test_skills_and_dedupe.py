"""Tests for skill alias normalization, once-per-posting counting, and deduplication."""

from backend.scout.analysis.dedupe import deduplicate_postings
from backend.scout.analysis.skills import aggregate_skills
from backend.scout.schemas import BatchResult, ExtractedPostingSkills, Posting


def test_skill_merging_once_per_posting_and_rejects_foreign_ids():
    batches = [
        BatchResult(
            batch_index=0,
            posting_ids=["p1", "p2"],
            extracted=[
                # postgres and PostgreSQL in same posting -> counted once for p1
                ExtractedPostingSkills(posting_id="p1", skills=["postgres", "PostgreSQL", "js"]),
                ExtractedPostingSkills(posting_id="p2", skills=["JavaScript", "py", "Python"]),
                # Hallucinated / foreign ID not in batch -> rejected
                ExtractedPostingSkills(posting_id="p999", skills=["Rust", "postgres"]),
            ],
        )
    ]

    skills = aggregate_skills(batches, total_analysed_postings=2)
    by_name = {s.skill: s for s in skills}

    assert by_name["PostgreSQL"].count == 1
    assert by_name["PostgreSQL"].posting_ids == ["p1"]
    assert by_name["PostgreSQL"].confidence == "Low"
    assert by_name["JavaScript"].count == 2
    assert by_name["JavaScript"].share == 1.0
    assert by_name["Python"].count == 1
    assert "Rust" not in by_name


def test_deduplication_id_composite_and_snippet():
    base_desc = (
        "We are looking for a skilled Data Analyst to build SQL dashboards, "
        "Python ETL pipelines, and executive KPI reporting across finance and growth teams."
    )
    postings = [
        Posting(job_id="1", title="Data Analyst", company="Acme Corp", location="Bangalore, Karnataka", description=base_desc),
        # Duplicate by ID
        Posting(job_id="1", title="Data Analyst", company="Acme Corp", location="Bangalore, Karnataka", description=base_desc),
        # Duplicate by normalized (title, company, city)
        Posting(job_id="2", title="Data Analyst!", company="Acme Corp.", location="Bangalore", description="Different snippet"),
        # Duplicate by near-identical snippet (reposted under slightly altered title/company)
        Posting(job_id="3", title="Senior Data Analyst", company="Acme India", location="Bengaluru", description=base_desc + " Apply now."),
        # Distinct posting
        Posting(job_id="4", title="BI Analyst", company="Beta Ltd", location="Bangalore", description="Tableau, Power BI, and Looker specialist needed."),
    ]

    unique, dupes = deduplicate_postings(postings)
    assert len(unique) == 2
    assert dupes == 3
    assert [p.job_id for p in unique] == ["1", "4"]
