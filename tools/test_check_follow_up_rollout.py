from datetime import datetime, timedelta

from check_follow_up_rollout import FollowUpDiagnostics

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
