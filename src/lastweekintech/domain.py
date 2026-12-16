"""
Domain models for the LastWeekIn.Tech pipeline.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime


def as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


@dataclass(frozen=True)
class Discovery:
    channel: str
    url: str
    discovered_at: str
    timestamp_basis: str


@dataclass(frozen=True)
class VerifiedUpdate:
    timestamp: datetime
    earliest_at: datetime
    sentence: str


@dataclass(frozen=True)
class VerifiedSource:
    publisher: str
    timestamp_basis: str
    discoveries: tuple[Discovery, ...]
    update: VerifiedUpdate | None = None


@dataclass
class Article:
    """Represents a single news article."""

    title: str
    url: str
    source: str
    content: str | None = None
    published_at: datetime | None = None

    hn_points: int | None = None
    # True for feeds that report on coverage rather than produce it (Techmeme).
    # Their presence in a cluster is corroboration, but the digest should link
    # to the original reporting, never to the aggregator's rewrite.
    aggregator: bool = False
    hn_discussion_url: str = ""
    feed_origins: tuple[str, ...] = ()
    feed_date_basis: str = ""
    verification: VerifiedSource | None = None


@dataclass
class SummaryEvidence:
    url: str
    excerpt: str
    model: str


def representative_article(articles: Iterable[Article]) -> Article | None:
    return max(
        articles,
        key=lambda a: (not a.aggregator, a.hn_points or 0, len(a.content or "")),
        default=None,
    )


@dataclass
class EarlierCoverage:
    date: str
    summary: str


@dataclass(frozen=True)
class EvidenceReference:
    """An editorial sentence's citation and the article readers can open."""

    evidence_id: str
    url: str


@dataclass
class Story:
    """Represents a deduplicated news story."""

    title: str
    articles: list[Article] = field(default_factory=list)
    summary: str | None = None
    score: float = 0.0
    category: str = "General Tech"
    # True when the Perplexity consensus check also carried this story.
    consensus: bool = False
    # Editorial notes are independently cited and reviewed.
    why: str | None = None
    summary_evidence: SummaryEvidence | None = None
    follow_up: EarlierCoverage | None = None
    why_evidence: tuple[EvidenceReference, ...] = ()
    reviewed_headline: str = ""
    watch_next: str | None = None
    watch_next_evidence: tuple[EvidenceReference, ...] = ()


@dataclass
class Digest:
    """One week's edition as the pipeline hands it to the publisher."""

    stories: list[Story] = field(default_factory=list)
    # The editor's 2-3 sentence read on the week; None when the editor did
    # not run, and the page renders without it.
    intro: str | None = None
    intro_evidence: tuple[EvidenceReference, ...] = ()


@dataclass(frozen=True)
class EditorialCopy:
    """Optional reader-facing prose tied to the source sentences it summarizes."""

    headline: str
    summary: str
    evidence: tuple[str, ...]


@dataclass
class AiBrief:
    """One AI Daily item: a story plus its analysis."""

    title: str
    articles: list[Article] = field(default_factory=list)
    theme: str = ""
    what_happened: str = ""
    why_it_matters: str = ""
    watch_next: str = ""
    score: float = 0.0
    what_happened_evidence: tuple[str, ...] = ()
    follow_up: EarlierCoverage | None = None
    why_it_matters_evidence: tuple[str, ...] = ()
    watch_next_evidence: tuple[str, ...] = ()
    reviewed_copy: EditorialCopy | None = None


@dataclass
class AiDigest:
    """One day's AI briefing as the pipeline hands it to the publisher."""

    briefs: list[AiBrief] = field(default_factory=list)
    # The briefer's 1-2 sentence read on the day; None when every model in
    # its fallback chain failed, in which case ``briefs`` is also empty.
    intro: str | None = None
    intro_evidence: tuple[EvidenceReference, ...] = ()
