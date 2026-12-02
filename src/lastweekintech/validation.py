"""The publish gate.

The pipeline degrades gracefully at every stage — a dead feed, a paywalled
article and a rate-limited model all shrug and continue. That is the right
behaviour for a batch job, but it means a run can succeed while producing a
digest nobody should read. This module is the one place that says no.
"""

import logging
from collections import Counter

from lastweekintech.config import Config
from lastweekintech.domain import Story, representative_article
from lastweekintech.quality import (
    CONTRACT,
    ENTITY_GROUNDING,
    LENGTH,
    MIN_SUMMARY_CHARS,
    NUMBER_GROUNDING,
    STUB_SUMMARIES,
    SUBJECT_COVERAGE,
    SUBSTANCE,
    TRUNCATION,
    assess_story,
)
from lastweekintech.text import article_url, normalize_url

# Checks that mean a summary is broken, as opposed to merely off-style or
# unprovable. Two are deliberately advisory:
#
#   LENGTH — a one-sentence summary is terse, not wrong, and an edition should
#   not be blocked over house style when the facts are sound.
#
#   ENTITY_GROUNDING — it fires on any proper noun absent from the extracted
#   source, and cannot tell invention from correct outside context. A live run
#   was rejected for naming Mozilla, Alibaba and Zhipu AI, all correct, none
#   present in the fetched pages, because extraction routinely returns a partial
#   body (an ad block, a model card). Invented *figures* still block: a number
#   absent from the source is far more likely to be wrong than a company name.
BLOCKING_CHECKS = frozenset({
    SUBSTANCE,
    TRUNCATION,
    SUBJECT_COVERAGE,
    NUMBER_GROUNDING,
    CONTRACT,
})

ADVISORY_CHECKS = frozenset({LENGTH, ENTITY_GROUNDING})
COMPLETENESS_CHECKS = frozenset({"story_count", "missing_summaries"})


class DigestValidationError(Exception):
    """Raised when a digest is not fit to publish."""

    def __init__(self, message: str, reasons: list[str] | None = None):
        super().__init__(message)
        self.reasons = reasons or []

    def can_publish_incomplete(self) -> bool:
        return bool(self.reasons) and COMPLETENESS_CHECKS.issuperset(self.reasons)


def has_summary(story: Story) -> bool:
    """Return True when a story carries a real summary."""
    summary = (story.summary or "").strip()
    return summary.lower() not in STUB_SUMMARIES and len(summary) >= MIN_SUMMARY_CHARS


def _has_summary_source(story: Story) -> bool:
    evidence = story.summary_evidence
    if evidence is None or not evidence.excerpt.strip() or not (url := article_url(evidence.url)):
        return False
    return any(
        article_url(article.url) == url
        and (article.content or "").strip().startswith(evidence.excerpt)
        for article in story.articles
    )


def validate_digest(stories: list[Story], config: Config) -> list[str]:
    """Return the reasons ``stories`` should not be published, if any."""
    return [message for _, message in _problems(stories, config)]


def _problems(stories: list[Story], config: Config) -> list[tuple[str, str]]:
    problems = []
    expected = config.digest.story_count

    if len(stories) != expected:
        problems.append(("story_count", f"expected {expected} stories, got {len(stories)}"))

    missing = [s.title for s in stories if not has_summary(s)]
    if len(missing) > config.digest.max_missing_summaries:
        problems.append((
            "missing_summaries",
            f"{len(missing)} stories without a usable summary "
            f"(limit {config.digest.max_missing_summaries}): {'; '.join(missing[:3])}",
        ))

    without_source = [
        story.title
        for story in stories
        if (story.summary or "").strip() and not _has_summary_source(story)
    ]
    if without_source:
        problems.append((
            "summary_evidence",
            f"{len(without_source)} summaries without matching article evidence: "
            f"{'; '.join(without_source[:3])}",
        ))

    # Present-but-bad is the other half of the problem: of 308 summaries in the
    # archive, 48% were empty and a further 23% were cut off mid-word. The
    # checks in quality.py catch the second kind, which reads as real text.
    weak = [
        (story.title, blocking)
        for story, blocking in (
            (s, BLOCKING_CHECKS.intersection(assess_story(s).failed_checks))
            for s in stories
            if has_summary(s)
        )
        if blocking
    ]
    if len(weak) > config.digest.max_low_quality_summaries:
        failed_checks = sorted({check for _, checks in weak for check in checks})
        problems.append((
            "summary_quality",
            f"{len(weak)} summaries failed quality checks "
            f"(limit {config.digest.max_low_quality_summaries}): {', '.join(failed_checks)}",
        ))

    urls = []
    linkless = []
    for story in stories:
        article = representative_article(story.articles)
        if article is not None and (url := normalize_url(article.url)):
            urls.append(url)
        else:
            linkless.append(story.title)
    if linkless:
        problems.append((
            "missing_links",
            f"{len(linkless)} stories without a link: {'; '.join(linkless[:3])}",
        ))

    duplicates = {url for url, count in Counter(urls).items() if count > 1}
    if duplicates:
        problems.append(("duplicate_links", f"{len(duplicates)} duplicate stories in the digest"))

    return problems


def assert_publishable(stories: list[Story], config: Config) -> None:
    """Raise :class:`DigestValidationError` unless ``stories`` is fit to publish."""
    problems = _problems(stories, config)
    if problems:
        raise DigestValidationError(
            "Refusing to publish this digest: " + "; ".join(message for _, message in problems),
            [code for code, _ in problems],
        )
    logging.info(f"Publish gate passed: {len(stories)} stories, all with usable summaries.")
