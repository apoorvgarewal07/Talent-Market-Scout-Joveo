"""Adzuna API client with disk cache, throttling, tenacity retries, and LangChain tool."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Annotated, Any

import httpx
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from ..config import (
    ADZUNA_CACHE_DIR,
    ADZUNA_MIN_REQUEST_INTERVAL,
    ADZUNA_RESULTS_PER_PAGE,
    CURRENCY_BY_COUNTRY,
)
from ..schemas import Posting

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"

_THROTTLE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0


class AdzunaError(Exception):
    """Transient or general Adzuna API error."""


class AdzunaRetryableError(AdzunaError):
    """429, 5xx, or network/timeout error eligible for backoff retry."""


class AdzunaAuthError(AdzunaError):
    """Invalid or missing Adzuna API credentials (401/403)."""


def _throttle() -> None:
    global _LAST_REQUEST_TS
    if ADZUNA_MIN_REQUEST_INTERVAL <= 0:
        return
    with _THROTTLE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_REQUEST_TS
        if elapsed < ADZUNA_MIN_REQUEST_INTERVAL:
            time.sleep(ADZUNA_MIN_REQUEST_INTERVAL - elapsed)
        _LAST_REQUEST_TS = time.monotonic()


def _cache_path(
    country: str,
    page: int,
    what: str,
    where: str,
    max_days_old: int,
    cache_dir: Path = ADZUNA_CACHE_DIR,
) -> Path:
    key_payload = json.dumps(
        {
            "country": country.lower(),
            "page": page,
            "what": what.strip().lower(),
            "where": where.strip().lower(),
            "max_days_old": max_days_old,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1.0, max=10.0),
    retry=retry_if_exception_type(AdzunaRetryableError),
)
def _fetch_with_retry(
    url: str,
    params: dict[str, Any],
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    _throttle()
    try:
        if client is not None:
            resp = client.get(url, params=params, timeout=15.0)
        else:
            resp = httpx.get(url, params=params, timeout=15.0)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise AdzunaRetryableError(f"Network/timeout error: {type(exc).__name__}") from exc

    if resp.status_code in (401, 403):
        raise AdzunaAuthError(
            f"Adzuna authentication failed (HTTP {resp.status_code}). Check ADZUNA_APP_ID and ADZUNA_APP_KEY."
        )
    if resp.status_code == 429 or resp.status_code >= 500:
        raise AdzunaRetryableError(f"Adzuna transient error (HTTP {resp.status_code}).")
    if resp.status_code >= 400:
        raise AdzunaError(f"Adzuna request error (HTTP {resp.status_code}).")

    try:
        return resp.json()
    except ValueError as exc:
        raise AdzunaRetryableError("Invalid JSON response from Adzuna.") from exc


def fetch_adzuna_page(
    country: str,
    page: int,
    what: str,
    where: str = "",
    max_days_old: int = 30,
    use_cache: bool = True,
    cache_dir: Path = ADZUNA_CACHE_DIR,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Fetch one page from Adzuna API with disk caching, throttling, and 3-attempt backoff."""
    c_file = _cache_path(country, page, what, where, max_days_old, cache_dir=cache_dir)
    if use_cache and c_file.exists() and time.time() - c_file.stat().st_mtime < 86400:
        try:
            return json.loads(c_file.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass

    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        raise AdzunaAuthError(
            "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY environment variables."
        )

    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": ADZUNA_RESULTS_PER_PAGE,
        "what": what,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if where.strip():
        params["where"] = where.strip()

    url = ADZUNA_BASE_URL.format(country=country.lower(), page=page)
    data = _fetch_with_retry(url, params, client=client)

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        c_file.write_text(json.dumps(data), encoding="utf-8")

    return data


def normalise_posting(raw: dict[str, Any], country: str) -> Posting:
    """Convert a raw Adzuna job dict into a typed Posting."""
    currency = CURRENCY_BY_COUNTRY.get(country.lower(), "USD")
    company_obj = raw.get("company") or {}
    location_obj = raw.get("location") or {}
    predicted_raw = raw.get("salary_is_predicted", "0")
    is_predicted = str(predicted_raw).strip().lower() in ("1", "true", "yes")

    return Posting(
        job_id=str(raw.get("id") or raw.get("redirect_url") or ""),
        title=(raw.get("title") or "").strip(),
        company=company_obj.get("display_name") if isinstance(company_obj, dict) else None,
        location=location_obj.get("display_name") if isinstance(location_obj, dict) else None,
        areas=(location_obj.get("area") or []) if isinstance(location_obj, dict) else [],
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_is_predicted=is_predicted,
        currency=currency,
        created=raw.get("created"),
        description=(raw.get("description") or "").strip(),
        url=raw.get("redirect_url"),
        source="adzuna",
    )


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str = "",
    max_days_old: int = 30,
    page: int = 1,
    state: Annotated[dict[str, Any] | None, InjectedState] = None,
) -> tuple[str, dict[str, Any]]:
    """Search real job advertisements via Adzuna.

    Args:
        what: Job title or keyword query (e.g. 'Data Analyst').
        where: City, state, or country location filter (e.g. 'Bangalore').
        max_days_old: Maximum age of postings in days (e.g. 30 or 60).
        page: 1-based results page number (50 results per page).
    """
    country = "us"
    if state and state.get("plan") is not None:
        plan = state["plan"]
        country = getattr(plan, "country_code", None) or (
            plan.get("country_code") if isinstance(plan, dict) else "us"
        ) or "us"
    elif state and state.get("request") is not None:
        req = state["request"]
        country = getattr(req, "country_code", None) or (
            req.get("country_code") if isinstance(req, dict) else "us"
        ) or "us"

    try:
        payload = fetch_adzuna_page(
            country=country,
            page=page,
            what=what,
            where=where,
            max_days_old=max_days_old,
        )
    except AdzunaAuthError:
        # Propagate auth failure so the run stops early with a clear message
        raise
    except AdzunaError as exc:
        return (
            f"Search error for '{what}' in '{where or country}' (page {page}): {exc}",
            {"postings": [], "total_matches": 0, "error": str(exc)},
        )

    raw_results = payload.get("results") or []
    total_matches = int(payload.get("count") or len(raw_results))
    postings = [normalise_posting(item, country) for item in raw_results if item.get("id") or item.get("redirect_url")]

    summary = (
        f"Query '{what}' in '{where or country}' (page {page}, max_days_old={max_days_old}): "
        f"total_matches={total_matches}, returned={len(postings)}. "
    )
    return summary, {
        "postings": [p.model_dump() for p in postings],
        "total_matches": total_matches,
        "error": None,
    }
