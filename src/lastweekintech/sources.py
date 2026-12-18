"""Verify AI Daily article identity and dating before ranking."""

import json
import logging
import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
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
from lastweekintech.quality import article_evidence_sentences, has_feed_markup, split_sentences
from lastweekintech.text import article_url, normalize_url, roundup_title

SourceDownload = Callable[[str], Download | str]
_MAX_CITATIONS = 3
_MAX_REVIEW_LINKS = 30
_MAX_LINKS_PER_COLLECTION = 4
_MAX_ADDITIONAL_ARTICLES = 12
_COLLECTION_TYPES = {"CollectionPage", "SearchResultsPage"}
_REVIEW_REASONS = {"undated", "unconfirmed_update", "missing_article_title", "collection_page"}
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
    # Full URLs stay in memory. Only redacted archive matches go into run reports.
    outcomes: dict[str, tuple[str, str]] = field(default_factory=dict, repr=False)

    def archive_matches(self, prior: dict[str, str]) -> list[dict[str, str]]:
        """Match complete normalized identities before removing query strings for reporting."""
        return [
            {
                "url": _review_url(key),
                "previous_date": prior[key],
                "channels": channels,
                "reason": reason,
            }
            for key, (channels, reason) in self.outcomes.items()
            if key in prior
        ]


def _review_url(key: str) -> str:
    return urlsplit(key)._replace(query="", fragment="").geturl()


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


def _collection_candidates(
    links: Iterable[str], known: set[str]
) -> dict[str, list[SourceCandidate]]:
    """Allow one bounded round of discoveries, independent of the parent signals."""
    children: dict[str, list[SourceCandidate]] = {}
    for link in links:
        key = normalize_url(link)
        if key and key not in known and key not in children:
            children[key] = [SourceCandidate(Article("", link, ""), "collection")]
            if len(children) == _MAX_ADDITIONAL_ARTICLES:
                break
    return children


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

    def verify(key: str) -> tuple[Article | None, str, str, list[str]]:
        group = grouped[key]
        url = group[0].article.url
        try:
            page = limiter.run(url, download)
            final = article_url(page.url) if isinstance(page, Download) else url
            if not final:
                return None, "invalid_final_url", "", []
            publisher = publisher_domain(final)
            if publisher in aggregator_domains:
                return None, "aggregator", normalize_url(final), []
            if group[0].channel == "collection" and publisher != publisher_domain(url):
                return None, "different_publisher", normalize_url(final), []
            metadata = _PageMetadata(final)
            if isinstance(page, Download):
                metadata.feed(page.body.decode("utf-8", errors="replace"))
                metadata.close()
            # A feed date or an embedded article must never date a rolling index.
            if (links := metadata.collection_links()) is not None:
                return None, "collection_page", normalize_url(final), links
            # Dated newsletter issues often declare themselves to be NewsArticle.
            # Only follow links in the reporting area, never inherit the issue date.
            if roundup_title(metadata.title):
                return (
                    None,
                    "collection_page",
                    normalize_url(final),
                    list(metadata.report_links.values()),
                )
            article, reason = _verify_page(group, page, final, start, end, observed_at, metadata)
            return article, reason, normalize_url(final), []
        except Exception as exc:  # noqa: BLE001 - one bad article must not cost the briefing
            logging.debug("AI Daily article verification failed: %s", type(exc).__name__)
            return None, "unavailable", "", []

    by_final_url: dict[str, Article] = {}
    resolved: dict[str, str] = {}
    rejected: Counter[str] = Counter()
    reasons = {}
    review: list[dict[str, str]] = []
    incomplete: list[tuple[str, str, str]] = []

    def check_batch(pool: ThreadPoolExecutor, pending: list[str]) -> list[str]:
        discovered = []
        for original, (verified, reason, final, links) in zip(
            pending, pool.map(verify, pending), strict=True
        ):
            if verified is None:
                incomplete.append((original, final, reason))
                discovered.extend(links)
                continue
            resolved[original] = final
            if existing := by_final_url.get(final):
                _merge_discoveries(existing, grouped[original], observed_at)
            else:
                by_final_url[final] = verified
        return discovered

    with ThreadPoolExecutor(max_workers=8) as pool:
        links = check_batch(pool, list(_round_robin(grouped)))
        if links:
            children = _collection_candidates(links, grouped.keys() | by_final_url.keys())
            grouped.update(children)
            check_batch(pool, list(_round_robin(children)))

    for original, final, reason in incomplete:
        group = grouped[original]
        # Another discovery can establish a publication date for the same
        # document, for example a publisher's feed paired with an HN redirect.
        if reason == "undated" and (existing := by_final_url.get(final)):
            _merge_discoveries(existing, group, observed_at)
            resolved[original] = final
            continue
        reasons[original] = reason
        channels = sorted({candidate.channel for candidate in group})
        for channel in channels:
            rejected[f"{channel}:{reason}"] += 1
        if reason in _REVIEW_REASONS and len(review) < _MAX_REVIEW_LINKS:
            url = _review_url(original)
            review.append({"url": url, "channels": ", ".join(channels), "reason": reason})
    outcomes = {}
    for key in sorted(resolved.keys() | reasons.keys()):
        channels_text = ", ".join(sorted({candidate.channel for candidate in grouped[key]}))
        reason = reasons.get(key) or ("verified" if resolved[key] == key else "redirected")
        outcomes[key] = (channels_text, reason)
    return VerificationResult(
        list(by_final_url.values()), resolved, dict(rejected), review, outcomes
    )


def _download_page(url: str) -> Download:
    return fetch_public(url, user_agent=USER_AGENT, timeout=REQUEST_TIMEOUT)


def _verify_page(
    group: list[SourceCandidate],
    page: Download | str,
    url: str,
    start: datetime,
    end: datetime,
    observed_at: datetime,
    metadata: "_PageMetadata",
) -> tuple[Article | None, str]:
    publisher = publisher_domain(url)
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
    if has_feed_markup(body):
        return None, "collection_page"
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

    if roundup_title(title):
        return None, "collection_page"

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


def _schema_nodes(data: Any) -> Iterator[dict[str, Any]]:
    """Visit top-level entities, excluding nested recommendations and breadcrumbs."""
    if isinstance(data, list):
        for item in data:
            yield from _schema_nodes(item)
    elif isinstance(data, dict):
        yield data
        yield from _schema_nodes(data.get("@graph"))


def _has_type(node: dict[str, Any], kinds: set[str]) -> bool:
    types = node.get("@type")
    return any(
        t in kinds for t in (types if isinstance(types, list) else [types]) if isinstance(t, str)
    )


def _address(node: dict[str, Any]) -> str:
    address = node.get("url") or node.get("mainEntityOfPage") or node.get("@id")
    if isinstance(address, dict):
        address = address.get("@id")
    return address if isinstance(address, str) else ""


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
        self._nodes: list[dict[str, Any]] = []
        self.report_links: dict[str, str] = {}
        self._content_depth = 0
        self._excluded_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag in {"article", "main"}:
            self._content_depth += 1
        if tag in {"header", "footer", "nav", "aside"}:
            self._excluded_depth += 1
        if (
            tag == "a"
            and self._content_depth
            and not self._excluded_depth
            and len(self.report_links) < _MAX_LINKS_PER_COLLECTION
            and (address := attributes.get("href"))
            and (link := self._link(address))
            and (path := urlsplit(link).path.strip("/"))
            and not path.casefold().endswith((
                ".mp3",
                ".mp4",
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
                ".svg",
                ".gif",
            ))
            and not normalize_url(self.url).startswith(normalize_url(link) + "/")
            and normalize_url(link) != normalize_url(self.url)
            and not {"sponsored", "ugc"}.intersection((attributes.get("rel") or "").split())
        ):
            self.report_links.setdefault(normalize_url(link), link)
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
        if tag in {"article", "main"}:
            self._content_depth = max(0, self._content_depth - 1)
        if tag in {"header", "footer", "nav", "aside"}:
            self._excluded_depth = max(0, self._excluded_depth - 1)
        if not self._capture or tag != self._capture:
            return
        self._capture = ""
        content = "".join(self._buffer)
        if tag == "title":
            self._title = content
            return
        try:
            self._nodes.extend(_schema_nodes(json.loads(content)))
        except (ValueError, RecursionError):
            return

    def _link(self, address: str) -> str:
        try:
            return article_url(urljoin(self.url, address))
        except ValueError:
            return ""

    def _schema_for(self, kinds: set[str]) -> dict[str, Any]:
        nodes = [node for node in self._nodes if _has_type(node, kinds)]
        for node in nodes:
            address = _address(node)
            if address and normalize_url(self._link(address)) == normalize_url(self.url):
                return node
        return nodes[0] if len(nodes) == 1 and not _address(nodes[0]) else {}

    def collection_links(self) -> list[str] | None:
        """None for an ordinary page, an empty list for an index without usable links."""
        collection = self._schema_for(_COLLECTION_TYPES)
        if not collection:
            return None
        listing = collection.get("mainEntity", collection)
        if not isinstance(listing, dict):
            return []
        if (ref := listing.get("@id")) and "itemListElement" not in listing:
            listing = next(
                (
                    node
                    for node in self._nodes
                    if node.get("@id") == ref and _has_type(node, {"ItemList"})
                ),
                {},
            )
        items = listing.get("itemListElement")
        if not isinstance(items, list):
            return []
        links: dict[str, str] = {}
        publisher = publisher_domain(self.url)
        page_key = normalize_url(self.url)
        for entry in items:
            item = entry.get("item", entry) if isinstance(entry, dict) else entry
            address = _address(item) if isinstance(item, dict) else item
            if not isinstance(address, str) or not (url := self._link(address)):
                continue
            key = normalize_url(url)
            if key == page_key or publisher_domain(url) != publisher:
                continue
            links.setdefault(key, url)
            if len(links) == _MAX_LINKS_PER_COLLECTION:
                break
        return list(links.values())

    def dating(self) -> tuple[datetime | None, str]:
        schema = self._schema_for(_ARTICLE_TYPES)
        if moment := _timestamp(schema.get("datePublished")):
            self.published.append(moment)
        if moment := _timestamp(schema.get("dateModified")):
            self.modified.append(moment)
        published = min(self.published, default=None)
        return as_utc(published) if published else None, "page_published"

    @property
    def title(self) -> str:
        headline = self._schema_for(_ARTICLE_TYPES).get("headline")
        title = self._og_title or (headline if isinstance(headline, str) else "") or self._title
        return " ".join(title.split())[:300]
