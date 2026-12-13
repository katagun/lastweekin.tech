import json
from datetime import datetime, timedelta
from types import SimpleNamespace

from check_follow_up_rollout import FollowUpDiagnostics, save_report

from lastweekintech.ai_daily import _attach_follow_ups
from lastweekintech.domain import Article, Story, VerifiedSource, VerifiedUpdate
from lastweekintech.sources import SourceCandidate, VerificationResult


def test_diagnostics_distinguish_verification_rejection_and_shortlist_cutoff():
    generated = datetime.fromisoformat("2026-12-05T13:15:00+00:00")
    current_date = generated.date() + timedelta(days=1)
    later = generated + timedelta(hours=2)
    original = "The company introduced a new service in Canada."
    change = "The company opened the service to customers in Germany."
    articles = [
        Article("A new service", f"https://example.com/story-{i}", "Example", original)
        for i in range(6)
    ]
    archive = [
        {
            "date": generated.date().isoformat(),
            "generated_at": generated.isoformat(),
            "stories": [{"url": article.url, "what_happened": original} for article in articles],
        }
    ]
    updates = [
        VerifiedUpdate(later, later, change),
        VerifiedUpdate(later, later, change),
        None,
        VerifiedUpdate(later, generated, change),
        VerifiedUpdate(later, later, original),
    ]
    for article, update in zip(articles, updates, strict=False):
        article.verification = VerifiedSource("example.com", "article", (), update)
    candidates = [SourceCandidate(article, "feed") for article in articles]
    verified = VerificationResult(articles[:-1], {}, {}, [])
    stories = [Story(article.title, [article]) for article in verified.articles]

    diagnostics = FollowUpDiagnostics(archive)
    diagnostics.observe_verification(candidates, verified)
    _attach_follow_ups(stories, archive, current_date)
    diagnostics.observe_ranked(stories)
    shortlisted = stories[:1]

    assert diagnostics.report(sum(bool(story.follow_up) for story in shortlisted)) == {
        "intake_matching_archived_urls": 6,
        "verified_matching_archived_urls": 5,
        "ranked_stories_with_matching_source": 5,
        "ranked_follow_up_rejections": {
            "no_verified_update_note": 1,
            "rejected_by_novelty_check": 1,
            "update_not_after_earlier_coverage": 1,
        },
        "eligible_before_shortlist": 2,
        "eligible_below_shortlist": 1,
        "eligible_on_shortlist": 1,
    }


def test_archive_matches_only_in_artifact(tmp_path, capsys):
    url = "https://publisher.com/news"
    archive = [{"date": "2026-11-27", "stories": [{"url": url}]}]
    candidates = [
        SourceCandidate(Article("News", url + "?utm_source=private#fragment", ""), "search")
    ]
    diagnostics = FollowUpDiagnostics(archive)
    verified = SimpleNamespace(articles=[], resolved={}, review=[{"url": url, "reason": "undated"}])
    diagnostics.observe_verification(candidates, verified)
    save_report({"opt_in": diagnostics.report(0)}, diagnostics.matches, tmp_path)
    assert url not in capsys.readouterr().out
    report = json.loads((tmp_path / "follow-up-rollout.json").read_text())
    assert report["archived_source_matches"] == [
        {"url": url, "channels": "search", "previous_date": "2026-11-27", "reason": "undated"}
    ]
    assert "private" not in str(report)


def test_records_verification_outcome_outside_review_sample():
    url = "https://example.com/archive"
    archive = [{"date": "2026-11-27", "stories": [{"url": url}]}]
    diagnostics = FollowUpDiagnostics(archive)
    verified = SimpleNamespace(
        articles=[],
        resolved={},
        review=[],
        outcomes={url: ("collection", "outside_window")},
        archive_matches=lambda prior: [
            {
                "url": url,
                "channels": "collection",
                "previous_date": prior[url],
                "reason": "outside_window",
            }
        ],
    )
    diagnostics.observe_verification([], verified)
    assert diagnostics.report(0)["intake_matching_archived_urls"] == 1
    assert diagnostics.matches == [
        {
            "url": url,
            "channels": "collection",
            "previous_date": "2026-11-27",
            "reason": "outside_window",
        }
    ]
