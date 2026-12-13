"""Verify AI Daily article identity and dating before ranking."""

import json
import logging
import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlsplit

from tld import get_fld

from lastweekintech.domain import Article, Discovery, VerifiedSource, VerifiedUpdate, as_utc
from lastweekintech.download import Download, fetch_public
from lastweekintech.pipeline import (
    REQUEST_TIMEOUT,
    USER_AGENT,
    _HostRateLimiter,
    extract_article_text,
)
from lastweekintech.quality import article_evidence_sentences, split_sentences
from lastweekintech.text import article_url, normalize_url

SourceDownload = Callable[[str], Download | str]
_MAX_CITATIONS = 3
_MAX_REVIEW_LINKS = 30
_REVIEW_REASONS = {"undated", "unconfirmed_update", "missing_article_title"}
_PUBLISHED_FIELDS = {"article:published_time", "datepublished"}
_UPDATED_FIELDS = {"article:modified_time", "datemodified"}
_ARTICLE_TYPES = {"Article", "NewsArticle", "BlogPosting", "TechArticle", "ReportageNewsArticle"}
_UPDATE_NOTE = re.compile(
    r"(?:^|[.!?])\s*(?:updates?|corrections?)\s*[:—(,-]\s*"
    r"(?P<date>\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?)?|\d{1,2}/\d{1,2}/\d{4}|"
    r"[a-z]{3,9}\.?\s+\d{1,2},\s+\d{4})(?=$|[\s.,:;)—-])",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class SourceCandidate:
    article: Article
    channel: str


@dataclass
class VerificationResult:
    articles: list[Article]
    resolved: dict[str, str]
    rejected: dict[str, int]
    review: list[dict[str, str]]


def publisher_domain(url: str) -> str:
    """Group subdomains using the bundled Public Suffix List."""
    parsed = urlsplit(url)
    return get_fld(parsed, fail_silently=True) or (parsed.hostname or "").removeprefix("www.")


def search_citations(urls: list[str]) -> list[str]:
    unique = {}
    for url in urls:
        if (key := normalize_url(url)) and key not in unique:
            unique[key] = url
            if len(unique) == _MAX_CITATIONS:
                break
    return list(unique.values())


def _round_robin(grouped: dict[str, list[SourceCandidate]]) -> Iterator[str]:
    """Keep the network workers from queuing up behind one publisher."""
    hosts: dict[str, deque[str]] = defaultdict(deque)
    for url in grouped:
        hosts[urlsplit(url).netloc].append(url)
    while hosts:
        for host, urls in list(hosts.items()):
            yield urls.popleft()
            if not urls:
                del hosts[host]


def verify_daily_sources(
    candidates: list[SourceCandidate],
    start: datetime,
    end: datetime,
    *,
    download: SourceDownload | None = None,
    delay: float = 0.5,
    aggregator_domains: frozenset[str] = frozenset(),
) -> VerificationResult:
    observed_at = datetime.now(UTC)
    grouped: dict[str, list[SourceCandidate]] = defaultdict(list)
    for candidate in candidates:
        if key := normalize_url(candidate.article.url):
            grouped[key].append(candidate)
    limiter = _HostRateLimiter(delay)
    download = download or _download_page

    def verify(group: list[SourceCandidate]) -> tuple[Article | None, str, str]:
        url = group[0].article.url
        try:
            page = limiter.run(url, download)
            final = article_url(page.url) if isinstance(page, Download) else url
            article, reason = _verify_page(
                group, page, final, start, end, observed_at, aggregator_domains
            )
            return article, reason, normalize_url(final)
        except Exception as exc:  # noqa: BLE001 - one bad article must not cost the briefing
            logging.debug("AI Daily article verification failed: %s", type(exc).__name__)
            return None, "unavailable", ""

    by_final_url: dict[str, Article] = {}
    resolved = {}
    rejected: Counter[str] = Counter()
    review: list[dict[str, str]] = []
    incomplete = []
    if grouped:
        scheduled = list(_round_robin(grouped))
        with ThreadPoolExecutor(max_workers=8) as pool:
            for original, (verified, reason, final) in zip(
                scheduled, pool.map(verify, (grouped[url] for url in scheduled)), strict=True
            ):
                if verified is None:
                    incomplete.append((original, final, reason))
                    continue
                resolved[original] = final
                if existing := by_final_url.get(final):
                    _merge_discoveries(existing, grouped[original], observed_at)
                else:
                    by_final_url[final] = verified
    for original, final, reason in incomplete:
        group = grouped[original]
        # Another discovery can establish a publication date for the same
        # document, for example a publisher's feed paired with an HN redirect.
        if reason == "undated" and (existing := by_final_url.get(final)):
            _merge_discoveries(existing, group, observed_at)
            resolved[original] = final
            continue
        channels = sorted({candidate.channel for candidate in group})
        for channel in channels:
            rejected[f"{channel}:{reason}"] += 1
        if reason in _REVIEW_REASONS and len(review) < _MAX_REVIEW_LINKS:
            url = urlsplit(original)._replace(query="", fragment="").geturl()
            review.append({"url": url, "channels": ", ".join(channels), "reason": reason})
    return VerificationResult(list(by_final_url.values()), resolved, dict(rejected), review)


def _download_page(url: str) -> Download:
    return fetch_public(url, user_agent=USER_AGENT, timeout=REQUEST_TIMEOUT)


def _verify_page(
    group: list[SourceCandidate],
    page: Download | str,
    url: str,
    start: datetime,
    end: datetime,
    observed_at: datetime,
    aggregator_domains: frozenset[str],
) -> tuple[Article | None, str]:
    if not url:
        return None, "invalid_final_url"
    publisher = publisher_domain(url)
    if publisher in aggregator_domains:
        return None, "aggregator"

    metadata = _PageMetadata(url)
    if isinstance(page, Download):
        metadata.feed(page.body.decode("utf-8", errors="replace"))
        metadata.close()

    # The feed date is usable for a direct publisher link. A redirected link
    # to a different publisher needs dating on the destination itself.
    direct_feeds = [
        a
        for a in group
        if a.channel == "feed"
        and not a.article.aggregator
        and publisher_domain(a.article.url) == publisher
        and any(publisher_domain(origin) == publisher for origin in a.article.feed_origins)
    ]
    native_hn = next(
        (
            a.article
            for a in group
            if a.channel == "hacker_news"
            and normalize_url(a.article.hn_discussion_url) == normalize_url(url)
        ),
        None,
    )
    date, basis = metadata.dating()
    if date is None and direct_feeds:
        dated_feeds = [a.article for a in direct_feeds if a.article.published_at]
        if dated_feeds:
            feed = min(dated_feeds, key=lambda a: as_utc(a.published_at or end))
            date, basis = feed.published_at, feed.feed_date_basis
    if date is None and native_hn:
        date, basis = native_hn.published_at, "hn_original_post"

    # Template and SEO edits can change the modification timestamp. Check the
    # date on the reader-visible note before using a modification as evidence.
    modified = min(metadata.modified, default=None)
    can_be_update = (
        modified is not None and start <= modified <= end and (date is None or date <= modified)
    )
    fresh = date is not None and start <= date <= end and basis != "feed_updated"
    if not fresh and not can_be_update:
        return None, "undated" if date is None else "outside_window"

    body = extract_article_text(page.body, url) if isinstance(page, Download) else page
    if not body.strip():
        return None, "no_article_body"
    update = (
        _confirmed_update(
            body,
            max(start, date) if fresh and date else start,
            modified,
            language=metadata.language,
        )
        if can_be_update and modified is not None
        else None
    )
    if not fresh:
        if update is None:
            return None, "unconfirmed_update"
        date, basis = update.timestamp, "page_update_note"

    title = metadata.title
    if not title and direct_feeds:
        title = direct_feeds[0].article.title
    if not title and native_hn:
        title = native_hn.title
    if not title:
        return None, "missing_article_title"

    points = [a.article.hn_points for a in group if a.article.hn_points is not None]
    discoveries = tuple(dict.fromkeys(_discovery(a, observed_at) for a in group))
    source = VerifiedSource(publisher, basis, discoveries, update)
    return Article(
        title, url, publisher, body, date, max(points, default=None), verification=source
    ), ""


def _discovery(candidate: SourceCandidate, observed_at: datetime) -> Discovery:
    submitted = candidate.article.published_at if candidate.channel == "hacker_news" else None
    date = as_utc(submitted or observed_at)
    basis = "hn_submission" if submitted is not None else "intake_observed"
    return Discovery(candidate.channel, candidate.article.url, date.isoformat(), basis)


def _merge_discoveries(
    article: Article, group: list[SourceCandidate], observed_at: datetime
) -> None:
    assert article.verification is not None
    # Both requests resolved to this same document. Keep its report once and
    # retain all the ways it was found, plus the strongest HN signal.
    new = (_discovery(candidate, observed_at) for candidate in group)
    discoveries = tuple(dict.fromkeys((*article.verification.discoveries, *new)))
    article.verification = replace(article.verification, discoveries=discoveries)
    points = [
        p for p in (article.hn_points, *(a.article.hn_points for a in group)) if p is not None
    ]
    article.hn_points = max(points, default=None)


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
        return parsed if parsed.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _note_date(value: str, language: str) -> date | None:
    # Do not use the modification date to guess which way round a numeric date reads.
    if "/" in value:
        if language != "en-us":
            return None
        try:
            return datetime.strptime(value, "%m/%d/%Y").date()
        except ValueError:
            return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        for pattern in ("%B %d, %Y", "%b %d, %Y"):
            try:
                return datetime.strptime(value.replace(".", ""), pattern).date()
            except ValueError:
                continue
        return None


def _confirmed_update(
    body: str, start: datetime, modified: datetime, *, language: str = ""
) -> VerifiedUpdate | None:
    updates = []
    for note in _UPDATE_NOTE.finditer(body):
        value = " ".join(note["date"].split())
        if moment := _timestamp(value):
            earliest = timestamp = moment
        elif (day := _note_date(value, language)) == modified.date():
            # A date-only note could have been written at any time that day.
            # Use the publisher's offset to check the earliest possible time.
            earliest = datetime.combine(day, time.min, tzinfo=modified.tzinfo)
            timestamp = modified
        else:
            continue
        if start <= earliest <= modified:
            # Keep the first complete sentence on the dated note's line.
            # The surrounding report can still describe the original event.
            passage = body[note.end() : note.end() + 440].split("\n", 1)[0].lstrip(" \t.:;,)—-")
            opening = next(iter(split_sentences(passage)), "")
            # Remove only the publisher's explicit clarification wrapper. Keep the
            # complete assertion, including its attribution, scope and negation.
            opening = re.sub(
                r"^This (?:post|article) has been updated to clarify that the ",
                "The ",
                opening,
            )
            sentence = next(iter(article_evidence_sentences(opening)), "")
            updates.append(VerifiedUpdate(as_utc(timestamp), as_utc(earliest), sentence))
    return max(updates, key=lambda update: update.timestamp, default=None)


def _schema_articles(data: Any) -> Iterator[dict[str, Any]]:
    if isinstance(data, list):
        for item in data:
            yield from _schema_articles(item)
    elif isinstance(data, dict):
        types = data.get("@type")
        types = types if isinstance(types, list) else [types]
        if any(t in _ARTICLE_TYPES for t in types if isinstance(t, str)):
            yield data
        yield from _schema_articles(data.get("@graph"))


class _PageMetadata(HTMLParser):
    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.language = ""
        self.published: list[datetime] = []
        self.modified: list[datetime] = []
        self._title: str = ""
        self._og_title: str = ""
        self._capture: str = ""
        self._buffer: list[str] = []
        self._articles: list[dict[str, Any]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "html":
            self.language = (attributes.get("lang") or "").strip().casefold()
        if tag == "title" or (tag == "script" and attributes.get("type") == "application/ld+json"):
            self._capture = tag
            self._buffer = []
        if tag not in {"meta", "time"}:
            return
        field = (
            attributes.get("property") or attributes.get("name") or attributes.get("itemprop") or ""
        ).lower()
        value = attributes.get("content") if tag == "meta" else attributes.get("datetime")
        if field == "og:title" and value:
            self._og_title = value
        if moment := _timestamp(value):
            if field in _PUBLISHED_FIELDS:
                self.published.append(moment)
            elif field in _UPDATED_FIELDS:
                self.modified.append(moment)

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self._capture or tag != self._capture:
            return
        self._capture = ""
        content = "".join(self._buffer)
        if tag == "title":
            self._title = content
            return
        try:
            self._articles.extend(_schema_articles(json.loads(content)))
        except (ValueError, RecursionError):
            return

    def _schema(self) -> dict[str, Any]:
        unnamed = []
        for article in self._articles:
            address = article.get("url") or article.get("mainEntityOfPage") or article.get("@id")
            if isinstance(address, dict):
                address = address.get("@id")
            if not isinstance(address, str):
                unnamed.append(article)
                continue
            try:
                if normalize_url(urljoin(self.url, address)) == normalize_url(self.url):
                    return article
            except ValueError:
                continue
        return unnamed[0] if len(self._articles) == len(unnamed) == 1 else {}

    def dating(self) -> tuple[datetime | None, str]:
        schema = self._schema()
        if moment := _timestamp(schema.get("datePublished")):
            self.published.append(moment)
        if moment := _timestamp(schema.get("dateModified")):
            self.modified.append(moment)
        published = min(self.published, default=None)
        return as_utc(published) if published else None, "page_published"

    @property
    def title(self) -> str:
        headline = self._schema().get("headline")
        title = self._og_title or (headline if isinstance(headline, str) else "") or self._title
        return " ".join(title.split())[:300]
