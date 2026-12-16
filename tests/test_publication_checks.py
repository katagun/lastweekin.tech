"""The report must alert on incomplete publication without echoing story text."""

import json
from pathlib import Path

import pytest

from tools.check_editorial import check, issues


@pytest.mark.parametrize("daily", [True, False])
def test_publication_flags_missing_notes_evidence_and_duplicate_sources(daily):
    edition = json.loads(Path("data/ai/latest.json" if daily else "data/latest.json").read_text())
    a, b = edition["stories"][:2]
    a["why_it_matters" if daily else "why"] = " "
    b["watch_next_evidence"] = []
    a["url"] = "https://example.org/report?utm_source=feed"
    b["url"] = "https://example.org/report/"
    problems = issues(edition, daily=daily)
    assert "Story 1 missing Why it matters" in problems
    assert "Story 2 missing evidence for What to watch" in problems
    assert "Possible duplicate stories 1 and 2" in problems


def test_relevance_requires_ai_in_account_or_title_and_ignores_impact():
    generic = {
        "title": "Storage costs fall for manufacturers",
        "what_happened": "Retailers cut prices.",
        "why_it_matters": "This could help AI companies.",
    }
    report = issues(
        {"stories": [generic, dict(generic, title="AI training storage costs fall")]}, daily=True
    )
    assert "Story 1 has weak AI relevance" in report
    assert "Story 2 has weak AI relevance" not in report
    assert not any("weak AI" in s for s in issues({"stories": [generic]}, daily=False))


def test_primary_identifiers_distinguish_related_stories():
    stories = [
        {"title": "Vendor patches server flaw", "summary": f"Vendor patched CVE-2026-{code}."}
        for code in (12345, 12346, 12345)
    ]
    report = issues({"stories": stories}, daily=False)
    assert [s for s in report if "duplicate" in s] == ["Possible duplicate stories 1 and 3"]


def test_annotations_and_summary_are_safe_and_return_failure(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    data = tmp_path / "data"
    data.mkdir()
    (data / "latest.json").write_text(
        json.dumps({"stories": [{"title": "\n::warning::untrusted"}]})
    )
    assert check(tmp_path) == 1
    log = capsys.readouterr().out
    assert "::error file=data/latest.json" in log
    assert "Missing introduction" in log and "Unexpected story count" in log
    assert "Story 1 missing What to watch" in summary.read_text()
    assert "AI Daily — Unable to read edition" in summary.read_text()
    assert "untrusted" not in log + summary.read_text()
