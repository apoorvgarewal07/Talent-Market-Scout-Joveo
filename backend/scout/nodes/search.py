"""Search planning, optional plan review, tool-calling fetch agent, dedupe/relevance, and broadening."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from ..config import (
    BROADENED_DATE_RANGE_DAYS,
    DEFAULT_DATE_RANGE_DAYS,
    MAX_TOOL_CALLS_PER_ATTEMPT,
    MIN_RELEVANT_POSTINGS,
    TARGET_POSTINGS,
    get_llm,
)
from ..analysis.dedupe import deduplicate_postings
from ..prompts import (
    BROADEN_SEARCH_PROMPT,
    FETCH_AGENT_SYSTEM_PROMPT,
    PLAN_SEARCH_PROMPT,
    RELEVANCE_FILTER_PROMPT,
)
from ..schemas import Posting, RelevanceFilterResult, SearchPlan
from ..state import ScoutState
from ..tools.adzuna import AdzunaAuthError, search_jobs


def plan_search(state: ScoutState) -> dict[str, Any]:
    """Build the initial SearchPlan from the clarified HiringRequest."""
    req = state["request"]
    prompt = PLAN_SEARCH_PROMPT.format(
        role=req.role,
        location=req.location or req.country_code.upper(),
        country_code=req.country_code,
        seniority=req.seniority,
        work_mode=req.work_mode,
    )

    assumptions: list[str] = []
    try:
        llm = get_llm(temperature=0.0)
        plan: SearchPlan = llm.with_structured_output(SearchPlan).invoke(prompt)
    except Exception:
        plan = SearchPlan(
            title_variants=[req.role],
            location=req.location,
            country_code=req.country_code,
            date_range_days=DEFAULT_DATE_RANGE_DAYS,
            target_count=TARGET_POSTINGS,
            include_remote_keyword=(req.work_mode == "remote"),
        )

    plan.country_code = req.country_code
    plan.location = req.location
    if not 7 <= plan.date_range_days <= 90:
        plan.date_range_days = DEFAULT_DATE_RANGE_DAYS
    plan.target_count = TARGET_POSTINGS
    plan.title_variants = [t.strip() for t in plan.title_variants if t.strip()]
    if not plan.title_variants:
        plan.title_variants = [req.role]
    if req.work_mode == "remote":
        plan.include_remote_keyword = True
        assumptions.append(
            "Remote work mode requested: added 'remote' as a search keyword as an approximation."
        )

    return {
        "plan": plan,
        "tool_calls_in_attempt": 0,
        "assumptions": assumptions,
    }


def review_plan(state: ScoutState) -> dict[str, Any]:
    """Optionally pause for user approval or edits of the SearchPlan."""
    if not state.get("require_plan_review", False):
        return {}

    plan = state["plan"]
    error = ""
    while True:
        decision = interrupt({"plan": plan.model_dump(), "error": error})
        if decision is True:
            return {}
        try:
            allowed = {"title_variants", "location", "date_range_days", "target_count"}
            if not isinstance(decision, dict) or decision.keys() - allowed:
                raise ValueError("Edit titles, location, days or target count only.")
            updated = SearchPlan.model_validate({**plan.model_dump(), **decision}, strict=True)
            updated.title_variants = [t.strip() for t in updated.title_variants if t.strip()]
            if not updated.title_variants or not 7 <= updated.date_range_days <= 90 or not 1 <= updated.target_count <= 1000:
                raise ValueError("Supply a title, 7–90 days and a target of 1–1000.")
            updated.location = updated.location.strip()
            req = state["request"]
            if updated.location != req.location:
                from ..config import resolve_country_code
                if not updated.location or resolve_country_code(updated.location, "") != req.country_code:
                    raise ValueError("Choose a supported location in the original country.")
            return {"plan": updated, "request": req.model_copy(update={"location": updated.location}),
                    "assumptions": [f"Approved search for {updated.location or updated.country_code} over {updated.date_range_days} days."]}
        except ValueError as exc:
            error = str(exc)


def fetch_agent(state: ScoutState) -> dict[str, Any]:
    """Model-driven search agent that chooses search_jobs tool arguments."""
    plan = state["plan"]
    calls_used = state.get("tool_calls_in_attempt", 0)
    remaining = max(0, MAX_TOOL_CALLS_PER_ATTEMPT - calls_used)

    if remaining <= 0:
        return {
            "messages": [
                AIMessage(content="Tool call budget reached for this search attempt; proceeding to process postings.")
            ]
        }

    system_msg = SystemMessage(
        content=FETCH_AGENT_SYSTEM_PROMPT.format(
            target_count=plan.target_count,
            title_variants=", ".join(plan.title_variants),
            location=plan.location or f"country-wide ({plan.country_code})",
            country_code=plan.country_code,
            date_range_days=plan.date_range_days,
            include_remote_keyword=plan.include_remote_keyword,
            drop_seniority=plan.drop_seniority,
            remaining_calls=remaining,
        )
    )

    existing_history = list(state.get("messages") or [])
    new_messages: list[Any] = []
    if not existing_history or not isinstance(existing_history[0], HumanMessage):
        starter = HumanMessage(
            content=(
                f"Search for '{plan.title_variants[0]}' in '{plan.location or plan.country_code}' "
                f"(max_days_old={plan.date_range_days})."
            )
        )
        history = [starter, *existing_history]
        if not existing_history:
            new_messages.append(starter)
    else:
        history = existing_history

    try:
        llm = get_llm(temperature=0.0).bind_tools([search_jobs])
        response = llm.invoke([system_msg, *history])
    except Exception as exc:
        return {"messages": [AIMessage(content="Search model unavailable.")],
                "errors": [f"Search model unavailable ({type(exc).__name__})."]}
    # Enforce tool-call cap if model emits more than remaining
    if getattr(response, "tool_calls", None) and len(response.tool_calls) > remaining:
        response.tool_calls = response.tool_calls[:remaining]

    new_messages.append(response)
    return {"messages": new_messages}


def tools_node(state: ScoutState) -> dict[str, Any]:
    """Execute search_jobs tool calls and store returned Posting artifacts into state."""
    messages = state.get("messages") or []
    last_msg = messages[-1] if messages else None
    tool_calls = getattr(last_msg, "tool_calls", None) or []

    tool_messages: list[ToolMessage] = []
    new_postings: list[Posting] = []
    successes = 0
    plan = state["plan"]
    errors: list[str] = []
    max_matches = state.get("total_adzuna_matches", 0)
    calls_count = state.get("tool_calls_in_attempt", 0)

    for tc in tool_calls:
        calls_count += 1
        call_id = tc.get("id", f"call-{calls_count}")
        name = tc.get("name", "")
        args = tc.get("args") or {}
        if name != "search_jobs":
            err = f"Unknown tool '{name}'; only 'search_jobs' is available."
            errors.append(err)
            tool_messages.append(ToolMessage(content=err, tool_call_id=call_id, name=name))
            continue

        try:
            query = str(args.get("what", "")).strip()
            page = max(1, int(args.get("page", 1)))
            if not query:
                raise ValueError("Missing search title")
            content, artifact = search_jobs.func(
                what=query,
                where=plan.location,
                max_days_old=plan.date_range_days,
                page=page,
                state=dict(state),
            )
        except AdzunaAuthError:
            raise
        except Exception as exc:
            err = f"Tool execution error: {type(exc).__name__}"
            errors.append(err)
            tool_messages.append(ToolMessage(content=err, tool_call_id=call_id, name=name))
            continue

        tool_messages.append(
            ToolMessage(content=content, artifact=artifact, tool_call_id=call_id, name=name)
        )
        if isinstance(artifact, dict):
            if artifact.get("error"):
                errors.append(str(artifact["error"]))
            expanded = bool(state.get("retry_count", 0) >= 2 and state.get("request") and state["request"].location)
            if not expanded and not artifact.get("error"):
                successes += 1
            matches = int(artifact.get("total_matches") or 0)
            if not expanded and matches > max_matches:
                max_matches = matches
            for raw_p in artifact.get("postings") or []:
                p = Posting.model_validate(raw_p)
                new_postings.append(p.model_copy(update={
                    "search_variant": query, "search_page": page, "search_days": plan.date_range_days,
                    "search_location": plan.location, "search_matches": matches,
                    "nationwide_expansion": expanded,
                }))

    return {
        "messages": tool_messages,
        "raw_postings": new_postings,
        "successful_searches": successes,
        "total_adzuna_matches": max_matches,
        "tool_calls_in_attempt": calls_count,
        "errors": errors,
    }


def in_market(posting: Posting, location: str) -> bool:
    """Compare the requested city/region with Adzuna's administrative areas."""
    target = location.partition(",")[0].strip().casefold()
    if not target or target in {"remote", "nationwide", "countrywide"}:
        return True
    aliases = {"bengaluru": "bangalore", "nyc": "new york", "new york city": "new york",
               "uk": "united kingdom", "gb": "united kingdom", "usa": "us", "united states": "us"}
    target = aliases.get(target, target)
    names = [*posting.areas, *(posting.location or "").split(",")]
    return any(aliases.get(v.strip().casefold(), v.strip().casefold()) == target for v in names)


def process_postings(state: ScoutState) -> dict[str, Any]:
    """Normalize, deduplicate, and filter irrelevant job titles."""
    raw_postings = list(state.get("raw_postings") or [])
    requested = state["request"].location
    eligible = [p for p in raw_postings if p.nationwide_expansion or in_market(p, requested)]
    excluded = len(raw_postings) - len(eligible)
    notes = [f"Excluded {excluded} ads outside the requested area or without a verifiable location."] if excluded else []
    unique_postings, dup_count = deduplicate_postings(eligible)

    if not unique_postings:
        return {"postings": [], "nationwide": [], "search_notes": notes}

    req = state["request"]
    irrelevant_ids: set[str] = set()

    # Filter in chunks of 50 to keep prompt compact
    chunk_size = 50
    errors: list[str] = []
    for i in range(0, len(unique_postings), chunk_size):
        chunk = unique_postings[i : i + chunk_size]
        lines = [
            f"- id={p.job_id} | title={p.title} | snippet={p.description[:140]}"
            for p in chunk
        ]
        prompt = RELEVANCE_FILTER_PROMPT.format(
            role=req.role,
            seniority=req.seniority,
            work_mode=req.work_mode,
            postings_text="\n".join(lines),
        )
        try:
            llm = get_llm(temperature=0.0).with_structured_output(RelevanceFilterResult)
            res: RelevanceFilterResult = llm.invoke(prompt)
            irrelevant_ids.update(set(res.irrelevant_job_ids).intersection(p.job_id for p in chunk))
        except Exception as exc:
            errors.append(f"Used conservative title matching for chunk {i // chunk_size} ({type(exc).__name__}).")
            words = set(req.role.casefold().split()) - {"senior", "junior", "mid-level"}
            irrelevant_ids.update(p.job_id for p in chunk if not words.issubset(p.title.casefold().split()))
            continue

    relevant = [p for p in unique_postings if p.job_id not in irrelevant_ids]
    assumptions = notes
    if dup_count > 0:
        assumptions.append(f"Removed {dup_count} duplicate posting(s) across search queries.")
    if irrelevant_ids:
        assumptions.append(f"Filtered {len(irrelevant_ids)} off-target posting(s) by title/snippet relevance.")

    return {
        "postings": [p for p in relevant if not p.nationwide_expansion],
        "nationwide": [p for p in relevant if p.nationwide_expansion],
        "search_notes": assumptions,
        "errors": errors,
    }


def broaden_search(state: ScoutState) -> dict[str, Any]:
    """Widen the SearchPlan when too few relevant postings were found, up to 2 retries."""
    plan = state["plan"]
    next_retry = state.get("retry_count", 0) + 1
    found_count = len(state.get("postings") or [])

    prompt = BROADEN_SEARCH_PROMPT.format(
        found_count=found_count,
        min_postings=MIN_RELEVANT_POSTINGS,
        next_retry=next_retry,
        title_variants=", ".join(plan.title_variants),
        location=plan.location or "(country-wide)",
        country_code=plan.country_code,
        date_range_days=plan.date_range_days,
        drop_seniority=plan.drop_seniority,
    )

    try:
        llm = get_llm(temperature=0.0)
        widened: SearchPlan = llm.with_structured_output(SearchPlan).invoke(prompt)
    except Exception:
        widened = plan.model_copy()

    # Enforce deterministic broadening invariants
    widened.country_code = plan.country_code
    widened.location = plan.location
    widened.target_count = plan.target_count
    widened.include_remote_keyword = plan.include_remote_keyword
    if not widened.title_variants:
        widened.title_variants = list(plan.title_variants)
    if next_retry == 1:
        widened.date_range_days = max(plan.date_range_days, BROADENED_DATE_RANGE_DAYS)
        assumption = (
            f"Search broadened (retry 1/2, found {found_count} < {MIN_RELEVANT_POSTINGS}): "
            f"widened date range to {widened.date_range_days} days."
        )
    else:
        widened.location = ""
        widened.drop_seniority = True
        widened.date_range_days = max(plan.date_range_days, BROADENED_DATE_RANGE_DAYS)
        assumption = (
            f"Search broadened (retry 2/2, found {found_count} < {MIN_RELEVANT_POSTINGS}): "
            f"widened location to country-wide ({widened.country_code}) and dropped seniority terms."
        )

    return {
        "plan": widened,
        "retry_count": next_retry,
        "tool_calls_in_attempt": 0,
        "assumptions": [assumption],
        "messages": [
            HumanMessage(
                content=(
                    f"Broadened search (retry {next_retry}): try variants {widened.title_variants} "
                    f"in '{widened.location or widened.country_code}' with max_days_old={widened.date_range_days}."
                )
            )
        ],
    }
