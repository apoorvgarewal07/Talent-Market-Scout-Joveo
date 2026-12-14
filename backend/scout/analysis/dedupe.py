"""Deterministic multi-stage deduplication for job postings."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..schemas import Posting

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def _norm_text(value: str | None) -> str:
    if not value:
        return ""
    cleaned = _PUNCT_RE.sub(" ", value.lower())
    return _WS_RE.sub(" ", cleaned).strip()


def _extract_city(location: str | None) -> str:
    if not location:
        return ""
    first_part = location.split(",")[0]
    return _norm_text(first_part)


def _is_near_identical_snippet(
    s1: str,
    s1_tokens: frozenset[str],
    s2: str,
    s2_tokens: frozenset[str],
    threshold: float = 0.88,
) -> bool:
    if len(s1) < 30 or len(s2) < 30:
        return False
    len_ratio = min(len(s1), len(s2)) / max(len(s1), len(s2))
    if len_ratio < threshold:
        return False
    # Fast token-set Jaccard prefilter avoids O(n^2) SequenceMatcher calls on distinct ads
    union_len = len(s1_tokens | s2_tokens)
    if union_len == 0:
        return False
    jaccard = len(s1_tokens & s2_tokens) / union_len
    if jaccard < 0.70:
        return False
    return SequenceMatcher(None, s1[:240], s2[:240]).ratio() >= threshold


def deduplicate_postings(postings: list[Posting]) -> tuple[list[Posting], int]:
    """Deduplicate postings by ID, then (title, company, city), then snippet similarity.

    Returns:
        Tuple of (unique_postings, duplicate_count).
    """
    unique: list[Posting] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    seen_snippet_set: set[str] = set()
    seen_snippets: list[tuple[str, frozenset[str]]] = []
    duplicates = 0

    for posting in postings:
        if posting.job_id in seen_ids:
            duplicates += 1
            continue

        key = (
            _norm_text(posting.title),
            _norm_text(posting.company),
            _extract_city(posting.location),
        )
        # Only use composite key when at least title and company are present
        if key[0] and key[1] and key in seen_keys:
            duplicates += 1
            continue

        norm_snippet = _norm_text(posting.description)
        snippet_tokens = frozenset(norm_snippet.split()) if norm_snippet else frozenset()
        if norm_snippet and (
            norm_snippet in seen_snippet_set
            or any(
                _is_near_identical_snippet(norm_snippet, snippet_tokens, prev, prev_tokens)
                for prev, prev_tokens in seen_snippets
            )
        ):
            duplicates += 1
            continue

        seen_ids.add(posting.job_id)
        if key[0] and key[1]:
            seen_keys.add(key)
        if norm_snippet:
            seen_snippet_set.add(norm_snippet)
            seen_snippets.append((norm_snippet, snippet_tokens))
        unique.append(posting)

    return unique, duplicates
