"""Intake, request assessment, human-in-the-loop clarification, and answer merging nodes."""

from __future__ import annotations

import logging
import re
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from ..config import FX_RATES_TO_USD, CURRENCY_BY_COUNTRY, get_llm, resolve_country_code
from ..prompts import APPLY_ANSWERS_PROMPT, ASSESS_REQUEST_PROMPT
from ..schemas import AnswerMergeResult, ClarificationAssessment, HiringRequest
from ..state import ScoutState

logger = logging.getLogger(__name__)


def requested_currency(text: str) -> tuple[str, str]:
    codes = "|".join(FX_RATES_TO_USD)
    match = re.search(rf"\b({codes})\b", text, re.I)
    if match:
        return match.group().upper(), ""
    unsupported = re.search(r"\b(?:JPY|CHF|CNY|AED|BRL|MXN|KRW|HKD|SEK|NOK|DKK|PLN)\b", text, re.I)
    return "", unsupported.group().upper() if unsupported else ""


def _invoke_structured(schema: type[Any], prompt: str) -> Any:
    llm = get_llm(temperature=0.0)
    structured = llm.with_structured_output(schema)
    return structured.invoke(prompt)


def intake(state: ScoutState, store: BaseStore | None = None) -> dict[str, Any]:
    """Validate the incoming request, map location to country code, and load preferences."""
    req = state.get("request")
    if req is None:
        raise ValueError("ScoutState.request is required.")
    if isinstance(req, dict):
        req = HiringRequest(**req)

    if not req.raw_query or not req.raw_query.strip():
        raise ValueError("HiringRequest.raw_query must not be empty.")

    assumptions: list[str] = []
    currency, unsupported = requested_currency(req.raw_query)
    if currency:
        req.currency, req.currency_explicit = currency, True
    if unsupported:
        assumptions.append(f"Unsupported currency {unsupported} requested.")
    # Load optional user preferences from SqliteStore / BaseStore
    if store is not None:
        try:
            pref_item = store.get(("preferences", state.get("profile_id", "default")), "hiring_defaults")
            if pref_item and isinstance(pref_item.value, dict):
                prefs = pref_item.value
                if prefs.get("currency") and not req.currency_explicit:
                    req.currency = prefs["currency"]
                    req.currency_explicit = True
                    assumptions.append(f"Loaded preferred target currency '{req.currency}' from user preferences.")
                if prefs.get("seniority") and req.seniority == "mid-level":
                    req.seniority = prefs["seniority"]
                    assumptions.append(f"Loaded preferred seniority '{req.seniority}' from user preferences.")
                if prefs.get("work_mode") and req.work_mode == "any":
                    req.work_mode = prefs["work_mode"]
                    assumptions.append(f"Loaded preferred work mode '{req.work_mode}' from user preferences.")
        except Exception as exc:
            logger.warning("Failed to load preferences from store: %s", exc)

    country_code = resolve_country_code(req.location or req.raw_query, default=req.country_code or "us")
    req.country_code = country_code
    if not req.currency_explicit:
        mapped_currency = CURRENCY_BY_COUNTRY.get(country_code, "USD")
        if mapped_currency != req.currency:
            req.currency = mapped_currency

    return {
        "request": req,
        "retry_count": state.get("retry_count", 0),
        "tool_calls_in_attempt": 0,
        "assumptions": assumptions,
    }


def assess_request(state: ScoutState) -> dict[str, Any]:
    """Assess whether the hiring request is clear or needs up to 3 clarifying questions."""
    req = state["request"]
    prompt = ASSESS_REQUEST_PROMPT.format(raw_query=req.raw_query)

    try:
        assessment: ClarificationAssessment = _invoke_structured(ClarificationAssessment, prompt)
    except Exception as exc:
        # Recover through the same interactive pause.
        req.role = req.role or req.raw_query.strip()
        return {
            "is_clear": False,
            "questions": ["Which specific job title?", "Which city and country?"],
            "request": req,
            "errors": [f"assess_request LLM fallback: {type(exc).__name__}"],
        }

    assumptions: list[str] = []
    if assessment.parsed_role:
        req.role = assessment.parsed_role
    elif not req.role:
        req.role = req.raw_query.strip()

    country = assessment.parsed_country_code.lower()
    explicit = assessment.parsed_currency.upper()
    if explicit in FX_RATES_TO_USD and not requested_currency(req.raw_query)[0]:
        req.currency, req.currency_explicit = explicit, True
    if assessment.parsed_location:
        req.location = assessment.parsed_location
        req.country_code = country if country in CURRENCY_BY_COUNTRY else resolve_country_code(req.location, default=req.country_code)
        if not req.currency_explicit:
            req.currency = CURRENCY_BY_COUNTRY.get(req.country_code, req.currency)

    if assessment.parsed_seniority:
        req.seniority = assessment.parsed_seniority
    elif assessment.is_clear and req.seniority == "mid-level":
        req.seniority = "mid-level"
        assumptions.append("Seniority not specified; assumed mid-level.")

    if assessment.parsed_work_mode != "any":
        req.work_mode = assessment.parsed_work_mode

    questions = [q.strip() for q in assessment.questions if q.strip()][:3] if not assessment.is_clear else []
    if not req.location and assessment.is_clear and req.work_mode != "remote":
        questions.append("Which city and country should the search cover?")
        assessment.is_clear = False
    _, unsupported = requested_currency(req.raw_query)
    if country and country not in CURRENCY_BY_COUNTRY:
        questions = [f"Which city and supported country should replace {req.location}? Choose {', '.join(CURRENCY_BY_COUNTRY)}."] + questions[:2]
        assessment.is_clear = False
    if explicit and explicit not in FX_RATES_TO_USD:
        unsupported = explicit
    if unsupported:
        questions = questions[:2] + [f"Which supported currency should replace {unsupported}? Choose {', '.join(FX_RATES_TO_USD)}."]
        assessment.is_clear = False
    if not assessment.is_clear and not questions:
        questions = [
            "Which specific role or engineering discipline are you hiring for?",
            "Which city or remote region should the search target?",
        ]

    return {
        "is_clear": assessment.is_clear,
        "questions": questions,
        "request": req,
        "assumptions": assumptions,
    }


def ask_user(state: ScoutState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() to collect user answers."""
    questions = state.get("questions") or []
    raw_answers = interrupt(questions)
    if isinstance(raw_answers, list):
        answers = [str(a) for a in raw_answers]
    elif isinstance(raw_answers, dict) and "answers" in raw_answers:
        val = raw_answers["answers"]
        answers = [str(a) for a in val] if isinstance(val, list) else [str(val)]
    else:
        answers = [str(raw_answers)]
    vague = {"", "any", "anything", "whatever", "unsure", "i don't know", "idk", "no idea", "not sure", "skip"}
    answers = (answers + [""] * len(questions))[:len(questions)]
    unresolved = [i for i, a in enumerate(answers) if a.strip().casefold().strip(".?!") in vague]
    notes = []
    if unresolved:
        followups = ["Please be more specific. " + questions[i] for i in unresolved]
        extra = interrupt(followups)
        extra = extra if isinstance(extra, list) else [extra]
        for j, i in enumerate(unresolved):
            value = str(extra[j]).strip() if j < len(extra) else ""
            notes.append(f"Initial vague answer to '{questions[i]}': {answers[i] or '(blank)'}.")
            answers[i] = value
    return {"answers": answers, "assumptions": notes}


def apply_answers(state: ScoutState) -> dict[str, Any]:
    """Merge user clarification answers into the HiringRequest and record assumptions."""
    req = state["request"]
    questions = state.get("questions") or []
    answers = state.get("answers") or []

    q_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions)) or "(none)"
    a_text = "\n".join(f"{i+1}. {a}" for i, a in enumerate(answers)) or "(no answer provided)"

    prompt = APPLY_ANSWERS_PROMPT.format(
        raw_query=req.raw_query,
        questions=q_text,
        answers=a_text,
    )

    invalid_market = False
    confirmed_country = False
    try:
        merged: AnswerMergeResult = _invoke_structured(AnswerMergeResult, prompt)
        req.role = merged.role or req.role or req.raw_query
        req.location = merged.location or req.location
        if merged.seniority != "mid-level" or "mid" in (req.raw_query + a_text).lower():
            req.seniority = merged.seniority or req.seniority
        if merged.work_mode != "any":
            req.work_mode = merged.work_mode
        if merged.country_code and merged.country_code.lower() not in CURRENCY_BY_COUNTRY:
            invalid_market = True
        if merged.country_code.lower() in CURRENCY_BY_COUNTRY:
            req.country_code = merged.country_code.lower()
            confirmed_country = True
        if merged.currency.upper() in FX_RATES_TO_USD and not requested_currency(req.raw_query)[0]:
            req.currency, req.currency_explicit = merged.currency.upper(), True
        assumptions = list(merged.assumptions)
    except Exception as exc:
        for q, a in zip(questions, answers):
            if re.search(r"city|location|region|country", q, re.I):
                req.location = a.strip() or req.location
            elif re.search(r"discipline|role|title", q, re.I):
                req.role = a.strip() or req.role
        req.role = req.role or req.raw_query
        assumptions = [
            f"Clarification merge fallback used ({type(exc).__name__}); proceeded with best-effort defaults."
        ]

    currency, unsupported = requested_currency(" ".join(answers))
    if unsupported:
        assumptions.append(f"Unsupported currency {unsupported}. Using {req.currency}.")
    if currency:
        req.currency, req.currency_explicit = currency, True
    if not confirmed_country:
        req.country_code = resolve_country_code(req.location or req.raw_query, default=req.country_code)
    if invalid_market or (any("supported country" in q for q in questions)
                          and not resolve_country_code(req.location, "") and
                          not confirmed_country):
        return {"request": req, "blocked": True,
                "errors": ["Unsupported location. Start a new request with a supported city and country."]}
    if not req.currency_explicit:
        req.currency = CURRENCY_BY_COUNTRY.get(req.country_code, req.currency)
    return {
        "request": req,
        "assumptions": assumptions,
    }
