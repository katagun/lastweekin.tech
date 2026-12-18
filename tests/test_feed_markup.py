"""A flattened feed card must never become a cited fact or a publication fallback."""

import json
from datetime import timedelta
from hashlib import sha256

import pytest
from conftest import NOW, make_article
from test_ai_daily import page

from lastweekintech import pipeline
from lastweekintech.briefer import brief_evidence_problem
from lastweekintech.draft import read_draft, save_draft
from lastweekintech.evidence import source_citations, supported_analysis
from lastweekintech.publication import Publication
from lastweekintech.quality import check_contract, has_feed_markup
from lastweekintech.sources import SourceCandidate, verify_daily_sources
from tools.check_editorial import issues

URL = "https://example.com/new-models"
TITLE = "Mistral AI Releases Mistral 5 Flash and Nano Models With 1M Context Window"
CARD = f"1 {TITLE} AI Dec 17, 10:19 AM EST 4/4 "
FACT = "Mistral AI added two new models to its developer API."
DIRTY = (
    "← Back to live feed · 1 stories across 1 day Thursday, Dec 17, 2026 1 story "
    + f"{CARD}{CARD}{FACT}"
)


@pytest.mark.parametrize(
    "body",
    [
        DIRTY,
        CARD + CARD + FACT,
        "2 stories across 1 day Monday, May 4 " + FACT,
        "Return to news feed | " + FACT,
    ],
)
def test_feed_controls_cannot_be_evidence_or_copy(body):
    assert not check_contract(body).passed
    assert not source_citations(URL, body)
    article = make_article(title=TITLE, url=URL, content=body)
    assert brief_evidence_problem([(TITLE, [article], body, ("ref",))], 600)


def test_flattened_feed_rejected_despite_article_metadata(monkeypatch):
    source = make_article(title=TITLE, url=URL)
    response = page(URL, TITLE, published=NOW, body=DIRTY, structured=True)
    result = verify_daily_sources(
        [SourceCandidate(source, "search")],
        NOW - timedelta(days=1),
        NOW,
        download=lambda url: response,
        delay=0,
    )
    assert not result.articles
    assert result.rejected == {"search:collection_page": 1}
    monkeypatch.setattr(pipeline, "fetch_public", lambda *args, **kwargs: response)
    assert not pipeline._download_article_text(URL)


@pytest.mark.parametrize(
    "body",
    [
        "The network switched back to the live feed after the outage.",
        "The editors published 12 stories across 3 days during the event.",
        "The live feed launched at 10:19 AM EST on 4/4.",
        FACT,
    ],
)
def test_reported_events_are_not_feed_controls(body):
    assert not has_feed_markup(body)
    assert source_citations(URL, body)


@pytest.mark.parametrize(
    "text",
    [
        "Releases 1.108.33, 1.112.9 and 1.114.1 fix the full set.",
        "In a blog post published Thursday, the AI company described the experiment.",
    ],
)
def test_unanchored_intro_dropped_without_losing_the_good_sentence(text):
    assert supported_analysis(
        f"{text} {FACT}", ("bad", "good"), {"bad": text, "good": FACT}, limit=2
    ) == (FACT, ("good",))


@pytest.mark.parametrize(("product", "field"), [("weekly", "week"), ("ai_daily", "date")])
def test_previously_approved_contaminated_draft_cannot_be_published(tmp_path, product, field):
    day = "2026-12-18"
    edition = {
        field: day,
        "generated_at": NOW.isoformat(),
        "stories": [{"title": TITLE, "summary": DIRTY}],
    }
    path = tmp_path / "draft.json"
    with pytest.raises(ValueError, match="Feed navigation"):
        save_draft(path, product, edition)
    assert not path.exists()
    path.write_text(
        json.dumps({"version": 1, "validation": "passed", "product": product, "edition": edition})
    )
    with pytest.raises(ValueError, match="Feed navigation"):
        read_draft(path, sha256(path.read_bytes()).hexdigest())
    publication = Publication(tmp_path / "data", tmp_path / "site", field, day)
    with pytest.raises(ValueError, match="Feed navigation"):
        publication.publish(edition, [], lambda *args: pytest.fail("unexpected render"))
    assert not publication.archive_path.exists()
    assert any("Feed navigation" in msg for msg in issues(edition, daily=field == "date"))
