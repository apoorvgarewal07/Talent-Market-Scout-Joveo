"""Configuration, model initialization, FX rates, and domain constants."""

from __future__ import annotations

import logging
import os
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Search & graph thresholds
TARGET_POSTINGS = int(os.getenv("TARGET_POSTINGS", "100"))
MIN_RELEVANT_POSTINGS = int(os.getenv("MIN_RELEVANT_POSTINGS", "30"))
MAX_BROADEN_RETRIES = min(2, max(0, int(os.getenv("MAX_BROADEN_RETRIES", "2"))))
MAX_TOOL_CALLS_PER_ATTEMPT = int(os.getenv("MAX_TOOL_CALLS_PER_ATTEMPT", "8"))
BATCH_SIZE = max(1, min(200, int(os.getenv("BATCH_SIZE", "40"))))
DEFAULT_DATE_RANGE_DAYS = 30
BROADENED_DATE_RANGE_DAYS = 60
ADZUNA_RESULTS_PER_PAGE = 50

# Throttling, caching & local SQLite storage (anchored under backend/database/)
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = Path(os.getenv("SCOUT_DATA_DIR", str(BACKEND_DIR / "database")))
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
ADZUNA_MIN_REQUEST_INTERVAL = float(os.getenv("ADZUNA_MIN_REQUEST_INTERVAL", "0.5"))
ADZUNA_CACHE_DIR = Path(os.getenv("ADZUNA_CACHE_DIR", str(DATABASE_DIR / "cache" / "adzuna")))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(DATABASE_DIR / "outputs")))
PREFERENCES_DB_PATH = Path(os.getenv("PREFERENCES_DB_PATH", str(DATABASE_DIR / "preferences.db")))
CHECKPOINT_DB_PATH = Path(os.getenv("CHECKPOINT_DB_PATH", str(DATABASE_DIR / "checkpoints.db")))

# Confidence & outlook thresholds
HIGH_CONFIDENCE_MIN_POSTINGS = 30
HIGH_CONFIDENCE_MIN_COVERAGE = 0.50
MEDIUM_CONFIDENCE_MIN_POSTINGS = 10
OUTLOOK_MANY_ADS_THRESHOLD = 50
OUTLOOK_FRESH_SHARE = 0.35
OUTLOOK_MANY_EMPLOYERS_THRESHOLD = 20

# Currency & country mappings
CURRENCY_BY_COUNTRY: dict[str, str] = {
    "us": "USD",
    "gb": "GBP",
    "in": "INR",
    "au": "AUD",
    "ca": "CAD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
    "nz": "NZD",
    "za": "ZAR",
}

COUNTRY_ALIASES: dict[str, str] = {
    # India
    "india": "in",
    "in": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "new delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "gurugram": "in",
    "gurgaon": "in",
    "noida": "in",
    # US
    "us": "us",
    "usa": "us",
    "united states": "us",
    "america": "us",
    "texas": "us",
    "austin": "us",
    "california": "us",
    "san francisco": "us",
    "new york": "us",
    "seattle": "us",
    "boston": "us",
    "chicago": "us",
    # UK
    "uk": "gb",
    "gb": "gb",
    "united kingdom": "gb",
    "england": "gb",
    "london": "gb",
    "manchester": "gb",
    # Canada
    "canada": "ca",
    "ca": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    # Australia
    "australia": "au",
    "au": "au",
    "sydney": "au",
    "melbourne": "au",
    # Germany
    "germany": "de",
    "de": "de",
    "berlin": "de",
    "munich": "de",
    # Singapore
    "france": "fr", "paris": "fr", "netherlands": "nl", "amsterdam": "nl",
    "new zealand": "nz", "auckland": "nz", "south africa": "za",
    "singapore": "sg",
    "sg": "sg",
}

# Dated FX rate table to USD (used when converting between currencies)
FX_RATES_DATE = "2026-12-01"
FX_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.06,
    "CAD": 0.71,
    "AUD": 0.65,
    "SGD": 0.74,
    "INR": 0.0118,
    "NZD": 0.59,
    "ZAR": 0.055,
}

# Plausible pay ranges per currency for period inference and outlier filtering
PLAUSIBLE_SALARY_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "NZD": {"hourly": (15, 250), "monthly": (2000, 30000), "annual": (25000, 450000)},
    "ZAR": {"hourly": (25, 2000), "monthly": (3000, 150000), "annual": (40000, 3000000)},
    "USD": {
        "hourly": (12.0, 250.0),
        "monthly": (1800.0, 35000.0),
        "annual": (25000.0, 600000.0),
    },
    "GBP": {
        "hourly": (10.0, 200.0),
        "monthly": (1500.0, 28000.0),
        "annual": (20000.0, 450000.0),
    },
    "EUR": {
        "hourly": (12.0, 200.0),
        "monthly": (1800.0, 30000.0),
        "annual": (22000.0, 450000.0),
    },
    "INR": {
        "hourly": (200.0, 15000.0),
        "monthly": (15000.0, 800000.0),
        "annual": (200000.0, 15000000.0),
    },
    "CAD": {
        "hourly": (15.0, 250.0),
        "monthly": (2200.0, 35000.0),
        "annual": (30000.0, 550000.0),
    },
    "AUD": {
        "hourly": (20.0, 300.0),
        "monthly": (3000.0, 40000.0),
        "annual": (40000.0, 600000.0),
    },
    "SGD": {
        "hourly": (12.0, 250.0),
        "monthly": (2500.0, 40000.0),
        "annual": (30000.0, 600000.0),
    },
}


_SORTED_COUNTRY_ALIASES: list[tuple[str, re.Pattern[str], str]] = [
    (alias, re.compile(rf"\b{re.escape(alias)}\b"), code)
    for alias, code in sorted(COUNTRY_ALIASES.items(), key=lambda item: -len(item[0]))
]


def resolve_country_code(location: str | None, default: str = "us") -> str:
    """Map a city, state, or country string to an Adzuna 2-letter country code."""
    if not location:
        return default
    loc_lower = location.lower()
    if loc_lower.strip() != "in":
        loc_lower = re.sub(r"\bin\b", " ", loc_lower)
    for _alias, pattern, code in _SORTED_COUNTRY_ALIASES:
        if pattern.search(loc_lower):
            return code
    return default


def open_store() -> Any:
    """Open the persistent SqliteStore for user preferences, falling back to InMemoryStore."""
    try:
        from langgraph.store.sqlite import SqliteStore

        return SqliteStore.from_conn_string(str(PREFERENCES_DB_PATH))
    except Exception as exc:
        logger.warning("SqliteStore unavailable (%s); falling back to InMemoryStore.", exc)
        from langgraph.store.memory import InMemoryStore

        return nullcontext(InMemoryStore())


def _build_model(model_name: str, provider: str | None, temperature: float) -> Any:
    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {"temperature": temperature}
    if provider and ":" not in model_name:
        kwargs["model_provider"] = provider
    return init_chat_model(model_name, **kwargs)


def get_llm(temperature: float = 0.0) -> Any:
    """Return the configured chat model with optional fallback model."""
    primary_model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    primary_provider = os.getenv("LLM_PROVIDER", "google_genai")
    primary = _build_model(primary_model, primary_provider, temperature)

    fallback_model = os.getenv("LLM_FALLBACK_MODEL", "").strip()
    fallback_provider = os.getenv("LLM_FALLBACK_PROVIDER", "").strip() or None
    if fallback_model:
        try:
            fallback = _build_model(fallback_model, fallback_provider, temperature)
            return primary.with_fallbacks([fallback])
        except Exception as exc:
            logger.warning("Failed to initialize fallback model '%s': %s", fallback_model, exc)
    return primary
