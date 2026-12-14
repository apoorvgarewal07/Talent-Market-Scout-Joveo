"""Parallel batch analysis node (tools excluded, untrusted-data prompt)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import get_llm
from ..prompts import ANALYSE_BATCH_SYSTEM_PROMPT, ANALYSE_BATCH_USER_PROMPT
from ..schemas import BatchAnalysisLLMOutput, BatchResult, HiringRequest, Posting
from ..state import ScoutState


def analyse_batch(state: dict[str, Any]) -> dict[str, Any]:
    """Extract skills per posting for a single batch (~40 postings) without tools."""
    raw_batch = state.get("batch") or []
    batch: list[Posting] = [
        p if isinstance(p, Posting) else Posting(**p) for p in raw_batch
    ]
    batch_index = int(state.get("batch_index", 0))
    req = state.get("request")
    if isinstance(req, dict):
        req = HiringRequest(**req)
    role = req.role if req else "Target Role"
    seniority = req.seniority if req else "mid-level"

    posting_ids = [p.job_id for p in batch]
    if not batch:
        return {
            "batch_results": [
                BatchResult(batch_index=batch_index, posting_ids=[], extracted=[])
            ]
        }

    batch_lines = [
        f"ID: {p.job_id}\nTitle: {p.title}\nSnippet: {p.description}\n---"
        for p in batch
    ]
    messages = [
        SystemMessage(content=ANALYSE_BATCH_SYSTEM_PROMPT),
        HumanMessage(
            content=ANALYSE_BATCH_USER_PROMPT.format(
                role=role,
                seniority=seniority,
                batch_text="\n".join(batch_lines),
            )
        ),
    ]

    # Retry once on malformed structured output; get_llm() also includes fallback model
    last_err: Exception | None = None
    by_id = {}
    for _attempt in range(2):
        try:
            llm = get_llm(temperature=0.0)
            structured = llm.with_structured_output(BatchAnalysisLLMOutput)
            output: BatchAnalysisLLMOutput = structured.invoke(messages)
            valid_ids = set(posting_ids)
            filtered_items = [
                item for item in output.items if item.posting_id in valid_ids
            ]
            for item in filtered_items:
                by_id.setdefault(item.posting_id, item)
            missing = valid_ids - by_id.keys()
            if missing and _attempt == 0:
                continue
            return {
                "errors": [f"Batch {batch_index} omitted {len(missing)} postings."] if missing else [],
                "batch_results": [
                    BatchResult(
                        batch_index=batch_index,
                        posting_ids=posting_ids,
                        extracted=list(by_id.values()),
                        skipped_count=len(missing),
                    )
                ]
            }
        except Exception as exc:
            last_err = exc

    return {
        "batch_results": [
            BatchResult(
                batch_index=batch_index,
                posting_ids=posting_ids,
                extracted=list(by_id.values()),
                failed=not by_id,
                skipped_count=len(batch) - len(by_id),
                error=type(last_err).__name__,
            )
        ],
        "errors": [f"Batch {batch_index} incomplete ({len(batch) - len(by_id)} postings skipped): {type(last_err).__name__}"],
    }
