"""Pydantic v2 schemas for Talent Market Scout."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """Normalized hiring request parsed from user input."""

    raw_query: str
    role: str = ""
    location: str = ""
    country_code: str = "us"
    seniority: str = "mid-level"
    work_mode: Literal["any", "remote", "hybrid", "onsite"] = "any"
    currency: str = "USD"
    currency_explicit: bool = False


class ClarificationAssessment(BaseModel):
    """Structured LLM output deciding whether clarification is needed."""

    is_clear: bool
    questions: list[str] = Field(default_factory=list, max_length=3)
    reason: str = ""
    parsed_role: str = ""
    parsed_location: str = ""
    parsed_country_code: str = ""
    parsed_currency: str = ""
    parsed_seniority: str = ""
    parsed_work_mode: Literal["any", "remote", "hybrid", "onsite"] = "any"


class AnswerMergeResult(BaseModel):
    """Structured LLM output merging user clarification answers into the request."""

    role: str
    location: str
    country_code: str = ""
    currency: str = ""
    seniority: str = "mid-level"
    work_mode: Literal["any", "remote", "hybrid", "onsite"] = "any"
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    """Search parameters used by the fetching agent."""

    title_variants: list[str] = Field(default_factory=list)
    location: str = ""
    country_code: str = "us"
    date_range_days: int = 30
    target_count: int = 100
    include_remote_keyword: bool = False
    drop_seniority: bool = False


class Posting(BaseModel):
    """Normalized job posting from Adzuna."""

    job_id: str
    title: str
    company: str | None = None
    location: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    currency: str = "USD"
    created: str | None = None
    description: str = ""
    url: str | None = None
    areas: list[str] = Field(default_factory=list)
    search_variant: str = ""
    search_location: str = ""
    search_page: int = 1
    search_days: int = 30
    search_matches: int = 0
    nationwide_expansion: bool = False
    source: str = "adzuna"


class RelevanceFilterResult(BaseModel):
    """Structured LLM output identifying irrelevant posting IDs."""

    irrelevant_job_ids: list[str] = Field(default_factory=list)


class ExtractedPostingSkills(BaseModel):
    """Skills extracted for a single posting."""

    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchAnalysisLLMOutput(BaseModel):
    """Structured LLM output for a batch of postings."""

    items: list[ExtractedPostingSkills] = Field(default_factory=list)


class BatchResult(BaseModel):
    """Validated result of analysing one batch of postings."""

    batch_index: int
    posting_ids: list[str] = Field(default_factory=list)
    extracted: list[ExtractedPostingSkills] = Field(default_factory=list)
    failed: bool = False
    skipped_count: int = 0
    error: str | None = None


class SkillCount(BaseModel):
    """Normalized skill count with provenance."""

    skill: str
    count: int
    share: float
    posting_ids: list[str] = Field(default_factory=list)
    confidence: Literal["Low", "Medium"] = "Medium"


class EmployerCount(BaseModel):
    """Hiring employer posting count with provenance."""

    company: str
    count: int
    posting_ids: list[str] = Field(default_factory=list)


class SalaryStats(BaseModel):
    """Computed salary statistics in target currency."""

    currency: str
    sample_size: int = 0
    disclosed_count: int = 0
    usable_share: float = 0.0
    annual_by_id: dict[str, float] = Field(default_factory=dict)
    disclosure_share: float = 0.0
    excluded_predicted_count: int = 0
    excluded_outlier_count: int = 0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    band_available: bool = False
    confidence: Literal["Low", "Medium", "High"] = "Low"
    supporting_posting_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class MarketStats(BaseModel):
    """All deterministic statistics computed from postings and batch results."""

    total_raw_postings: int = 0
    total_unique_postings: int = 0
    total_analysed_postings: int = 0
    skipped_postings: int = 0
    distinct_employers: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    total_adzuna_matches: int = 0
    recency_unknown: int = 0
    nationwide_count: int = 0
    nationwide_salary: SalaryStats | None = None
    recency_last_7_days: int = 0
    recency_8_to_30_days: int = 0
    recency_over_30_days: int = 0
    share_older_than_30_days: float = 0.0
    demand_confidence: Literal["Low", "Medium", "High"] = "Low"
    top_skills: list[SkillCount] = Field(default_factory=list)
    salary: SalaryStats
    confidence: Literal["Low", "Medium", "High"] = "Low"
    confidence_reason: str = ""
    outlook: Literal["Favourable", "Competitive", "Hard to fill"] | None = None
    outlook_score: int = 0
    outlook_signals: list[str] = Field(default_factory=list)


class EvidenceRow(BaseModel):
    posting: Posting
    decision: str
    skills: list[str] | None = None


class MarketBrief(BaseModel):
    """Final structured market brief output."""

    request: HiringRequest
    stats: MarketStats
    executive_summary: str
    skill_insights: str
    compensation_insights: str
    outlook_one_line_reason: str = ""
    market_outlook_rationale: str
    suggested_job_title: str = ""
    salary_band_recommendation: str = ""
    lead_skills: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    attribution: str = "Powered by The Adzuna API (https://www.adzuna.com/)"
    generated_at: str = ""
    status: Literal["complete", "partial", "no_results", "unavailable"] = "complete"
    evidence: list[EvidenceRow] = Field(default_factory=list)
