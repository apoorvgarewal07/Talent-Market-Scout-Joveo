"""Tests for Adzuna API retry on 429/timeout, auth error, and disk caching."""

from unittest.mock import patch

import httpx
import pytest

from backend.scout.tools.adzuna import AdzunaAuthError, fetch_adzuna_page, search_jobs


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


def test_adzuna_429_retries_3_times_and_tool_returns_error_message(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr("backend.scout.tools.adzuna.ADZUNA_MIN_REQUEST_INTERVAL", 0.0)
    monkeypatch.setattr("backend.scout.tools.adzuna.ADZUNA_CACHE_DIR", tmp_path)

    calls = 0

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _FakeResponse(429)

    with patch("backend.scout.tools.adzuna.httpx.get", side_effect=fake_get), patch(
        "tenacity.nap.time.sleep", return_value=None
    ):
        content, artifact = search_jobs.func(what="Data Analyst", where="Bangalore", max_days_old=30, page=1, state=None)

    assert calls == 3
    assert "Search error" in content
    assert artifact["postings"] == []
    assert "429" in artifact["error"]


def test_adzuna_timeout_retries_3_times(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr("backend.scout.tools.adzuna.ADZUNA_MIN_REQUEST_INTERVAL", 0.0)

    calls = 0

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out")

    with patch("backend.scout.tools.adzuna.httpx.get", side_effect=fake_get), patch(
        "tenacity.nap.time.sleep", return_value=None
    ):
        with pytest.raises(Exception):
            fetch_adzuna_page("us", 1, "Engineer", cache_dir=tmp_path, use_cache=False)

    assert calls == 3


def test_adzuna_bad_api_key_stops_early_without_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "bad-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "bad-key")
    monkeypatch.setattr("backend.scout.tools.adzuna.ADZUNA_MIN_REQUEST_INTERVAL", 0.0)

    calls = 0

    def fake_get(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _FakeResponse(401)

    with patch("backend.scout.tools.adzuna.httpx.get", side_effect=fake_get):
        with pytest.raises(AdzunaAuthError):
            fetch_adzuna_page("us", 1, "Engineer", cache_dir=tmp_path, use_cache=False)

    assert calls == 1
