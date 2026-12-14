"""Skill alias normalization and once-per-posting counting."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from ..schemas import BatchResult, SkillCount

SKILL_ALIASES: dict[str, str] = {
    ".net": ".NET", ".net core": ".NET Core", "asp.net core": "ASP.NET Core",
    "api": "API", "apis": "APIs", "html": "HTML", "css": "CSS",
    "ci cd": "CI/CD",
    "analytics": "Analytics",
    "data science": "Data Science",
    "data engineering": "Data Engineering",
    "artificial intelligence": "AI",
    "postgres sql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "sql": "SQL",
    "nosql": "NoSQL",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "excel": "Microsoft Excel",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "genai": "Generative AI",
    "generative ai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "terraform": "Terraform",
    "linux": "Linux",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "r": "R",
    "looker": "Looker",
    "pandas": "pandas",
    "numpy": "NumPy",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "etl": "ETL",
    "elt": "ELT",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
}


def normalize_skill_name(raw_skill: str) -> str:
    """Normalize a raw skill string using the alias map."""
    cleaned = unicodedata.normalize("NFKC", raw_skill).strip(" \t,;:").rstrip(".")
    cleaned = re.sub(r"[\s_‐‑–—-]+", " ", cleaned)
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]
    return cleaned.casefold().title()


def aggregate_skills(
    batch_results: list[BatchResult],
    total_analysed_postings: int,
    top_n: int = 15,
) -> list[SkillCount]:
    """Aggregate normalized skills across validated batches, counting each skill once per posting."""
    skill_to_postings: dict[str, set[str]] = defaultdict(set)

    for batch in batch_results:
        if batch.failed:
            continue
        valid_ids = set(batch.posting_ids)
        for item in batch.extracted:
            # Reject IDs that were not in the batch
            if item.posting_id not in valid_ids:
                continue
            seen_for_posting: set[str] = set()
            for raw_skill in item.skills:
                canonical = normalize_skill_name(raw_skill)
                if not canonical or canonical in seen_for_posting:
                    continue
                seen_for_posting.add(canonical)
                skill_to_postings[canonical].add(item.posting_id)

    denom = total_analysed_postings if total_analysed_postings > 0 else 1
    ranked = sorted(
        skill_to_postings.items(),
        key=lambda kv: (-len(kv[1]), kv[0].lower()),
    )[:top_n]

    return [
        SkillCount(
            skill=skill,
            count=len(pids),
            share=round(len(pids) / denom, 4),
            posting_ids=sorted(pids),
            # Adzuna returns snippets only -> cap skill confidence at Medium
            confidence="Medium" if len(pids) >= 5 else "Low",
        )
        for skill, pids in ranked
    ]
