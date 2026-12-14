"""Validate saved examples and exercise the actual Streamlit results screen offline."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from backend.scout import config
from backend.scout.output.render import render_markdown
from backend.scout.schemas import MarketBrief

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["data_analyst_bangalore", "engineer_texas"])
def test_saved_brief(name):
    path = ROOT / "samples" / name
    brief = MarketBrief.model_validate_json(path.with_suffix(".json").read_bytes())
    assert render_markdown(brief) == path.with_suffix(".md").read_text(encoding="utf8")
    assert bool(brief.questions_asked) == (name == "engineer_texas")
    stats = brief.stats
    assert len(brief.evidence) == stats.total_raw_postings
    local = {row.posting.job_id: row for row in brief.evidence if row.decision == "in scope"}
    assert len(local) == stats.total_unique_postings
    assert len(stats.salary.annual_by_id) == stats.salary.sample_size
    assert set(stats.salary.annual_by_id) <= local.keys()
    assert len({s.skill.casefold() for s in stats.top_skills}) == len(stats.top_skills)
    for skill in stats.top_skills:
        assert sorted(pid for pid, row in local.items() if skill.skill in row.skills) == skill.posting_ids
        assert len(skill.posting_ids) == skill.count


def test_streamlit_results(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFERENCES_DB_PATH", tmp_path / "prefs.db")
    app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=30).run()
    assert not app.exception
    report = MarketBrief.model_validate_json((ROOT / "samples/engineer_texas.json").read_bytes())
    app.session_state["graph_result"] = {"brief": report}
    app.session_state["elapsed"] = 1.0
    app.run()
    assert not app.exception
    assert app.metric[0].value == str(report.stats.total_unique_postings)
    assert len(app.get("download_button")) == 3
