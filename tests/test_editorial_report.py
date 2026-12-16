import json

from lastweekintech.openrouter import OPENROUTER_BASE_URL
from tools.editorial_report import render, report_rows


def test_report_handles_partial_history_and_never_embeds_raw_attempts(tmp_path):
    for product in (tmp_path, tmp_path / "ai"):
        (product / "archive").mkdir(parents=True)
        (product / "archive" / "2026-12-13.json").write_text(
            json.dumps({
                "stories": [{"title": "Story", "summary": "A new fact.", "why": "A new fact."}]
            })
        )
    (tmp_path / "runs").mkdir()
    attempt = {
        "provider": OPENROUTER_BASE_URL,
        "model": "</script><script>unsafe()",
        "outcome": "rejected",
        "cost": 0.04,
        "fallback": True,
    }
    record = {
        "status": "published",
        "source_review": ["secret data"],
        "model_attempts": {
            "editor": [attempt, attempt | {"cost": None}, attempt | {"provider": "Perplexity"}]
        },
    }
    (tmp_path / "runs" / "2026-12-13.json").write_text(json.dumps(record))
    weekly, daily = report_rows(tmp_path)
    assert weekly["watch"] is None and daily["watch"] == 0
    assert not daily["calls"] and weekly["flags"]
    assert [c["cost"] for c in weekly["calls"]] == [0.04, None]
    assert weekly["calls"][0]["fallback"] is True
    target = tmp_path / "report.html"
    render(tmp_path, target)
    html = target.read_text()
    assert "secret data" not in html and "</script><script>unsafe" not in html


def test_weekly_report_counts_empty_watch_slots_as_gaps(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    stories = [{"title": "A", "watch_next": "Will it ship?"}, {"title": "B", "watch_next": ""}]
    (archive / "2026-12-14.json").write_text(json.dumps({"stories": stories}))
    [row] = report_rows(tmp_path)
    assert row["watch"] == 1 and row["count"] == 2
