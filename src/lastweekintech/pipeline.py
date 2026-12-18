"""
Core data pipeline for LastWeekIn.Tech.
"""

import calendar
import logging
import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

import feedparser
import trafilatura
from thefuzz import fuzz

from lastweekintech import discovery, hn, syndication
from lastweekintech import editor as editorial
from lastweekintech.config import Config
from lastweekintech.domain import (
    Article,
    Digest,
    EvidenceReference,
    Story,
    SummaryEvidence,
    as_utc,
    representative_article,
)
from lastweekintech.download import fetch_public
from lastweekintech.evidence import source_citations, supported_analysis
from lastweekintech.metrics import RunMetrics, summarizer_model
from lastweekintech.publication import list_archive, save_edition_json
from lastweekintech.quality import assess_summary, repeats, split_sentences
from lastweekintech.site import copy_assets, render_edition_pages
from lastweekintech.summarizer import Summarizer
from lastweekintech.text import (
    AI_CATEGORY,
    CATEGORY_PRECEDENCE,
    GENERAL_CATEGORY,
    article_url,
    contains_category_terms,
    count_category_terms,
    display_headline,
    normalize_url,
    roundup_title,
)
from lastweekintech.validation import BLOCKING_CHECKS

PACKAGE_DIR = Path(__file__).resolve().parent

DEFAULT_SITE_URL = "https://lastweekin.tech"

# A title mention is decisive; a body needs several mentions before a story is
# considered to be *about* a topic rather than merely mentioning it.
BODY_MENTION_THRESHOLD = 3
AI_BODY_MENTION_THRESHOLD = BODY_MENTION_THRESHOLD  # kept for existing callers

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# A default user agent gets a weekly batch job 403'd by most outlets, and a run
# that is blocked extracts nothing at all.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 10

# Containers holding "more stories" lists. trafilatura picks the page's main
# content by ranking candidate containers, and on some layouts a recirculation
# block wins: The Register served the same 3,442-character "MOST POPULAR" list
# as the body of every article, so the pipeline would have filed and summarized
# a story from other stories' headlines. Pruning these first is not a per-site
# rule — the class names are the ordinary conventions for the widget.
_RECIRCULATION_CLASSES = ("related", "most-popular", "sidebar", "recirc")
_RECIRCULATION_XPATH = [
    "//*[contains(translate(@class,"
    "'ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz'),"
    f"'{name}')]"
    for name in _RECIRCULATION_CLASSES
]
# Some sites really do put the article inside a "related-content" wrapper, where
# pruning removes the story itself. The two cases separate on an absolute floor
# rather than on a ratio: when pruning is right it still leaves a whole article,
# and when it is wrong it leaves a scrap. A ratio looks equivalent on the sample
# that motivated this and is not — it silently keeps the recirculation block
# whenever that block is more than twice the length of the article.
_MIN_PRUNED_BODY = 500

# Comments are excluded: a long thread swamps the article, and both the category
# classifier and the summarizer read this text as if it were the reporting.
_EXTRACT_OPTIONS: dict[str, Any] = {
    "include_comments": False,
    "include_tables": True,
}


def fetch_articles(
    config: Config,
    now: datetime | None = None,
    parse: Callable[[str], Any] | None = None,
    *,
    include_recent_updates: bool = False,
) -> list[Article]:
    """Fetch articles published inside the window from all configured RSS feeds."""
    parse = parse or _parse_feed
    now = as_utc(now or datetime.now(UTC))
    start_date = now - timedelta(days=config.window_days)

    articles = []
    for feed in config.feeds:
        logging.info(f"Fetching articles from {feed.name}...")
        try:
            parsed_feed = parse(feed.url)
        except Exception as e:  # noqa: BLE001 - one bad feed must not end the run
            logging.error(f"Failed to fetch or parse feed {feed.name}: {e}")
            continue

        rejected: Counter[str] = Counter()
        homepage = article_url(_entry_field(getattr(parsed_feed, "feed", None), "link"))
        origins = tuple(dict.fromkeys(url for url in (article_url(feed.url), homepage) if url))
        entries = getattr(parsed_feed, "entries", [])
        if not isinstance(entries, list):
            logging.warning(f"Ignoring a malformed entry list from {feed.name}.")
            continue
        for entry in entries:
            title = _entry_field(entry, "title")
            url = article_url(_entry_field(entry, "link"))
            if not title or not url:
                rejected["missing title or invalid link"] += 1
                continue

            try:
                published_at, date_basis = _entry_published(entry)
            except (ValueError, TypeError, OverflowError, OSError, IndexError):
                rejected["invalid publication time"] += 1
                continue
            if include_recent_updates and published_at and published_at < start_date:
                try:
                    updated = _entry_date(entry, "updated_parsed")
                except (ValueError, TypeError, OverflowError, OSError, IndexError):
                    updated = None
                if updated and start_date <= updated <= now:
                    published_at, date_basis = updated, "feed_updated"
            if published_at and not start_date <= published_at <= now:
                rejected["outside publication window"] += 1
                continue

            articles.append(
                Article(
                    title=title,
                    url=url,
                    source=feed.name,
                    published_at=published_at,
                    hn_points=None,
                    aggregator=feed.aggregator,
                    feed_origins=origins,
                    feed_date_basis=date_basis,
                )
            )
        if rejected:
            logging.info(f"Skipped entries from {feed.name}: {dict(rejected)}")

    logging.info(f"Fetched a total of {len(articles)} articles.")
    return articles


def _parse_feed(url: str) -> Any:
    result = fetch_public(url, user_agent=USER_AGENT, timeout=REQUEST_TIMEOUT)
    headers = {"content-location": result.url}
    if result.content_type:
        headers["content-type"] = result.content_type
    return feedparser.parse(result.body, response_headers=headers)


def _entry_field(entry: Any, name: str) -> str | None:
    value = getattr(entry, name, None)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _entry_published(entry: Any) -> tuple[datetime | None, str]:
    """Read a feed timestamp as UTC.

    feedparser hands back a UTC ``struct_time``; ``timegm`` interprets it as UTC
    where ``mktime`` would apply the local offset and skew every article.
    """
    for kind in ("published", "updated"):
        if moment := _entry_date(entry, f"{kind}_parsed"):
            return moment, f"feed_{kind}"
    return None, ""


def _entry_date(entry: Any, field: str) -> datetime | None:
    parsed = getattr(entry, field, None)
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=UTC) if parsed else None


def extract_content(
    articles: list[Article],
    download: Callable[[str], str] | None = None,
    delay: float = 0.5,
    max_workers: int = 8,
) -> list[Article]:
    """Extract the body text of each article.

    Downloads run concurrently across hosts but are spaced by ``delay`` seconds
    per host, so the run stays polite without serialising hundreds of fetches.
    Articles are never dropped: an empty body is data the later stages handle,
    and dropping it would silently shrink a story's source count.
    """
    download = download or _download_article_text
    limiter = _HostRateLimiter(delay)

    def extract(article: Article) -> None:
        try:
            article.content = limiter.run(article.url, download) or None
        except Exception as e:  # noqa: BLE001 - a paywall must not end the run
            logging.warning(f"Failed to extract content from {article.url}: {e}")
            article.content = None

    if articles:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(extract, articles))

    extracted = sum(1 for a in articles if a.content)
    logging.info(f"Extracted content for {extracted}/{len(articles)} articles.")
    return articles


_T = TypeVar("_T")


class _HostRateLimiter:
    """Serialise requests per host and space them by ``delay`` seconds."""

    def __init__(self, delay: float):
        self._delay = delay
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._last: dict[str, float] = {}

    def run(self, url: str, download: Callable[[str], _T]) -> _T:
        host = urlsplit(url).netloc.lower()
        with self._guard:
            lock = self._locks.setdefault(host, threading.Lock())

        with lock:
            wait = self._delay - (time.monotonic() - self._last.get(host, -self._delay))
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()
            return download(url)


def _download_article_text(url: str) -> str:
    """Fetch a page and return its article text."""
    result = fetch_public(url, user_agent=USER_AGENT, timeout=REQUEST_TIMEOUT)
    return extract_article_text(result.body, result.url)


# One parse at a time, process-wide. Downloads overlap freely in the thread
# pool — the network is where the minutes go — but the parses they hand to
# trafilatura do not: concurrent libxml2 parses corrupted the heap on the
# Linux runners ("free(): invalid pointer" on 2026-08-31 at one point in the
# extract stage, "double free or corruption" on the retry at another — a
# moving crash site is a race, not a document). macOS never reproduced it;
# its libxml2 is a different build. Serialising only the parse keeps the
# whole stage's wall clock within seconds of the concurrent version.
_PARSE_LOCK = threading.Lock()


def extract_article_text(html: str | bytes, url: str | None = None) -> str:
    """Extract the article body from a downloaded page.

    Separate from the download so the parsing rules can be tested against fixed
    HTML rather than the live web. Returns an empty string for anything that is
    not an article — a PDF, a plain text file, a JavaScript-rendered shell —
    which the caller stores as no content rather than treating as a failure.
    """
    # Trafilatura 2.4 can turn plain text containing "html" into a paragraph.
    # Look for a tag while preserving the original bytes for encoding detection.
    if isinstance(html, bytes):
        # UTF-16 and UTF-32 pad ASCII markup with zero bytes.
        has_tag = re.search(rb"<[A-Za-z][^<>]*>", html.replace(b"\0", b"")) is not None
    else:
        has_tag = re.search(r"<[A-Za-z][^<>]*>", html) is not None
    if not has_tag:
        return ""

    try:
        with _PARSE_LOCK:
            body = trafilatura.extract(html, url=url, **_EXTRACT_OPTIONS) or ""
            pruned = (
                trafilatura.extract(
                    html, url=url, prune_xpath=_RECIRCULATION_XPATH, **_EXTRACT_OPTIONS
                )
                or ""
            )
    except Exception as e:  # noqa: BLE001 - one malformed page must not end the run
        logging.warning(f"Failed to parse {url}: {e}")
        return ""

    if len(pruned) >= _MIN_PRUNED_BODY or len(pruned) >= len(body):
        return pruned
    return body


def cluster_articles(articles: list[Article]) -> list[Story]:
    """Cluster articles covering the same event into stories.

    Articles are visited in a deterministic order so the same input always
    produces the same clusters, and a match needs more than a high
    ``token_set_ratio``: that measure scores a strict subset at 100, which would
    merge "Apple" into every Apple headline of the week.
    """
    latest = datetime.max.replace(tzinfo=UTC)
    ordered = sorted(
        articles, key=lambda a: (as_utc(a.published_at) if a.published_at else latest, a.url)
    )
    index = _HeadlineIndex(a.title for a in ordered)

    stories: list[Story] = []
    for article in ordered:
        match = next((s for s in stories if index.same_story(article.title, s.title)), None)
        if match:
            match.articles.append(article)
        else:
            stories.append(Story(title=article.title, articles=[article]))

    for story in stories:
        prominent = _representative_article(story)
        if prominent:
            story.title = prominent.title

    logging.info(f"Clustered {len(articles)} articles into {len(stories)} stories.")
    return stories


# Tuned by replaying a measured live run of 508 real articles and reading every
# merge it produced.
#
# The fuzzy ratios alone could not do this job. Outlets rewrite a wire story
# hard: the four headlines about Anthropic watermarking Claude scored 60-83 on
# token_set and 45-81 on token_sort, so the old token_set >= 80 gate found 2
# multi-source clusters in the whole week. Dropping the ratios far enough to
# catch them let unrelated stories in, because a long headline accumulates
# accidental word overlap.
#
# What actually separates "same event" from "same beat" is *which* words two
# headlines share. Shared rare words ("watermark", "ringcentral") are evidence;
# shared common ones ("samsung", "windows", "google") are not, and this batch of
# headlines is its own corpus for deciding which is which. So the real gate is
# an inverse-document-frequency-weighted overlap, and token_set survives only as
# a cheap sanity floor.
TITLE_SET_THRESHOLD = 60
# Four shared keywords, not three: at three, "Samsung Galaxy Z Fold 8 Ultra
# review" merged with "The Best Samsung Galaxy S26 Cases" on {samsung, galaxy,
# ultra}. Four costs one true merge a week and buys zero false ones.
MIN_SHARED_KEYWORDS = 4
MIN_KEYWORD_OVERLAP = 0.5
# Two headlines this close are the same string with punctuation moved, which no
# keyword count can be asked to prove: "Qwen3.8 27B" and "Qwen3.8-27B" share one
# significant word between them.
NEAR_VERBATIM_SORT_THRESHOLD = 90

# Words too common in headlines to be evidence that two articles share a subject.
_HEADLINE_STOPWORDS = frozenset({
    "about",
    "after",
    "again",
    "against",
    "best",
    "could",
    "first",
    "from",
    "have",
    "into",
    "more",
    "most",
    "new",
    "news",
    "over",
    "says",
    "some",
    "still",
    "that",
    "their",
    "them",
    "then",
    "this",
    "what",
    "when",
    "will",
    "with",
    "your",
})


_CVE = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.I)


def _primary_cve(lead: str) -> str | None:
    match = _CVE.search(lead)
    return match[0].upper() if match else None


class _HeadlineIndex:
    """Scores headline pairs against the vocabulary of one batch of headlines.

    Not a global: the weighting is only meaningful relative to the week it was
    built from, so it is constructed per call to :func:`cluster_articles`.
    """

    def __init__(self, titles: Iterable[str]):
        self._document_frequency: Counter[str] = Counter()
        count = 0
        for title in titles:
            count += 1
            self._document_frequency.update(_keywords(title))
        self._documents = max(count, 1)

    def _idf(self, word: str) -> float:
        """Rarity of ``word`` in this batch.

        Smoothed as ``log(1 + N/(1+df))`` rather than the textbook ``log(N/df)``
        so it stays positive: the plain form goes negative once a word appears
        in most documents, which turns a two-headline batch into nonsense.
        """
        return math.log(1 + self._documents / (1 + self._document_frequency[word]))

    def _weight(self, words: set[str]) -> float:
        return sum(self._idf(word) for word in words)

    def same_story(self, left: str, right: str) -> bool:
        """Decide whether two headlines describe the same event."""
        if (a := _primary_cve(left)) and (b := _primary_cve(right)):
            return a == b
        if fuzz.token_sort_ratio(left, right) >= NEAR_VERBATIM_SORT_THRESHOLD:
            return True

        left_words, right_words = _keywords(left), _keywords(right)
        shared = left_words & right_words
        if len(shared) < MIN_SHARED_KEYWORDS:
            return False

        # Normalise by the shorter headline, not the union: a wire story and a
        # 30-word Techmeme summary of it should still read as one event.
        denominator = min(self._weight(left_words), self._weight(right_words))
        if denominator <= 0 or self._weight(shared) / denominator < MIN_KEYWORD_OVERLAP:
            return False

        return fuzz.token_set_ratio(left, right) >= TITLE_SET_THRESHOLD


def _keywords(title: str) -> set[str]:
    """Significant words of a headline, crudely singularised.

    Bare numbers are dropped: six WIRED coupon posts shared {promo, code,
    august, 2026} and merged into one "story" purely on the year. Plurals are
    collapsed so "watermark" and "watermarks" count as the same evidence.
    """
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {
        _singular(w)
        for w in words
        if len(w) > 3 and w not in _HEADLINE_STOPWORDS and not w.isdigit()
    }


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _merge_event_coverage(candidates: list[Story]) -> list[Story]:
    """Combine overlapping leads before the editor or the ranked fallback picks slots.

    Compare only against the original lead of each higher-ranked candidate. A
    secondary report mentioning two events must never bridge them into one.
    """
    leads: list[tuple[Story, str | None, set[str], set[str]]] = []
    for story in candidates:
        article = _representative_article(story)
        body = (article.content if article else "") or ""
        lead = f"{story.title} {body[:700]}"
        # A patch report can cite an earlier CVE as background. Only compare
        # the primary identifier, and respect a mismatch even on similar leads.
        primary = _primary_cve(lead)
        title = _keywords(story.title)
        words = _keywords(lead)
        for prior, identifier, headline, context in leads:
            if primary and identifier:
                same = primary == identifier
            else:
                # Require the same protagonists/topic in both headlines and
                # substantial corroboration in the two opening paragraphs.
                shared = words & context
                same = (
                    len(title & headline) >= 2
                    and len(shared) >= 8
                    and len(shared) >= 0.5 * min(len(words), len(context))
                    and len(shared & (title | headline)) >= 4
                )
            if same:
                prior.articles.extend(story.articles)
                prior.consensus |= story.consensus
                break
        else:
            leads.append((story, primary, title, words))
    return [story for story, *_ in leads]


def dedupe_articles(articles: list[Article]) -> list[Article]:
    """Collapse articles that point at the same document.

    The same story reaches us from several feeds (and from Hacker News), often
    with tracking parameters appended. Keeping one entry per canonical URL stops
    a single article from inflating a story's source count.
    """
    by_url: dict[str, Article] = {}
    for article in articles:
        key = normalize_url(article.url)
        if not key:
            continue

        existing = by_url.get(key)
        if existing is None:
            by_url[key] = article
            continue

        # Merge: keep whichever copy carries the richer data.
        if not existing.content and article.content:
            article.hn_points = _max_points(existing, article)
            by_url[key] = article
        else:
            existing.hn_points = _max_points(existing, article)

    logging.info(f"Deduplicated {len(articles)} articles into {len(by_url)} unique URLs.")
    return list(by_url.values())


def _max_points(*articles: Article) -> int | None:
    points = [a.hn_points for a in articles if a.hn_points is not None]
    return max(points) if points else None


# Two headlines this close describe the same event even when the outlets that
# ran them chose different links, which is how most repeats actually arrive.
REPEAT_TITLE_SIMILARITY = 85


def drop_recently_published(
    stories: list[Story],
    editions: list[dict[str, Any]],
    now: datetime,
    lookback: timedelta,
    keep_at_least: int,
    date_field: str = "week",
    metrics: RunMetrics | None = None,
    *,
    is_follow_up: Callable[[Story], bool] | None = None,
) -> list[Story]:
    """Remove stories the recent archive already published.

    Ranking is driven by Hacker News traction, which persists for days, so a
    story hot for eight days can top two consecutive editions. Under the old
    recency-driven ranking that never happened — zero repeats across 44
    archived editions — so this is reasoned from the new ranking rather than
    fitted to history.

    Both identity tests are used because repeats arrive both ways: the same
    canonical URL resurfacing on Hacker News, and a second outlet's write-up of
    a story we already ran. Everything here degrades to "publish it" on bad
    input; a broken archive must not be able to empty an edition. Nor may a
    week of repeats: ``keep_at_least`` restores the highest-ranked repeats until
    the digest can be filled, so the filter can only ever reorder a starved
    week, never shorten it.

    ``date_field`` names the key each edition dict's date lives under —
    "week" for the weekly digest's archive. A caller with a differently-shaped
    archive (a daily one, say) passes its own field name rather than this
    function needing to know anything about that pipeline.
    """
    if lookback <= timedelta(0) or not stories:
        return stories

    urls, titles = _recently_published(editions, now, lookback, date_field)
    if not urls and not titles:
        return stories

    fresh, repeats = [], []
    for story in stories:
        if not (is_follow_up and is_follow_up(story)) and _was_published(story, urls, titles):
            repeats.append(story)
        else:
            fresh.append(story)

    if not repeats:
        return stories

    shortfall = keep_at_least - len(fresh)
    restored = repeats[:shortfall] if shortfall > 0 else []
    if metrics is not None:
        metrics.repeats_restored = len(restored)
        metrics.repeats_dropped = len(repeats) - len(restored)
    if restored:
        logging.info(f"Restored {len(restored)} repeats to keep the edition full.")
    logging.info(f"Dropped {len(repeats) - len(restored)} stories published in a recent edition.")

    # Rebuild in the caller's order so the ranking survives the filter.
    kept = {id(s) for s in fresh} | {id(s) for s in restored}
    return [s for s in stories if id(s) in kept]


def _recently_published(
    editions: list[dict[str, Any]],
    now: datetime,
    lookback: timedelta,
    date_field: str = "week",
) -> tuple[set[str], list[str]]:
    """Collect the URLs and titles published within the lookback window."""
    cutoff = now.date() - lookback
    urls: set[str] = set()
    titles: list[str] = []

    for edition in editions:
        if not isinstance(edition, dict):
            continue
        published = _edition_date(edition.get(date_field))
        if published is None or not cutoff <= published <= now.date():
            continue
        entries = edition.get("stories")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            key = normalize_url(str(entry.get("url") or ""))
            if key:
                urls.add(key)
            for title in (entry.get("title"), entry.get("source_title")):
                if isinstance(title, str) and title.strip():
                    titles.append(title)

    return urls, titles


def _edition_date(week: Any) -> date | None:
    if not isinstance(week, str):
        return None
    try:
        return datetime.strptime(week, "%Y-%m-%d").date()
    except ValueError:
        return None


def _was_published(story: Story, urls: set[str], titles: list[str]) -> bool:
    if any(normalize_url(a.url) in urls for a in story.articles if a.url):
        return True
    return any(
        fuzz.token_sort_ratio(story.title, title) >= REPEAT_TITLE_SIMILARITY for title in titles
    )


def score_stories(stories: list[Story], config: Config, now: datetime | None = None) -> list[Story]:
    """Score stories on Hacker News traction, breadth of coverage and recency.

    Hacker News and recency are normalized to 0..1 before weighting. Breadth
    earns the fixed source weight for each additional distinct outlet.
    """
    now = as_utc(now or datetime.now(UTC))
    window_hours = config.window_days * 24

    for story in stories:
        points = max((a.hn_points or 0) for a in story.articles) if story.articles else 0
        hn_score = min(points, config.hn.points_cap) / config.hn.points_cap * config.weights.hn

        sources = {a.source for a in story.articles}
        src_score = max(len(sources) - 1, 0) * config.weights.src

        dates = [as_utc(a.published_at) for a in story.articles if a.published_at]
        age_hours = (now - max(dates)).total_seconds() / 3600 if dates else window_hours
        rec_score = _clamp01(1 - age_hours / window_hours) * config.weights.rec

        story.score = hn_score + src_score + rec_score

    return sorted(stories, key=lambda s: s.score, reverse=True)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def categorize_stories(stories: list[Story]) -> list[Story]:
    """Assign each story exactly one category from ``text.CATEGORIES``.

    Matching is word-bounded and considers the extracted body as well as the
    headline: a plain substring search over titles alone labelled "Britain",
    "train", "Hearing Aids" and "email" as AI stories.
    """
    for story in stories:
        story.category = _classify_story(story)

    counts = Counter(s.category for s in stories)
    logging.info(f"Categorized {len(stories)} stories: {dict(counts)}")
    return stories


def _classify_story(story: Story) -> str:
    """Pick a story's category, headlines first and in precedence order.

    Both passes sweep the whole precedence list before falling through, so an
    AI story is never filed as Security just because the Security regex
    happened to match a different article in the same cluster. Headlines are
    decisive; a body only speaks when no headline in the cluster did, and then
    only above a mention threshold, because one passing mention of "AI" in a
    long article does not make the article about AI.
    """
    titles = [story.title, *(a.title for a in story.articles)]
    for category in CATEGORY_PRECEDENCE:
        if any(contains_category_terms(title, category) for title in titles):
            return category

    for category in CATEGORY_PRECEDENCE:
        mentions = max(
            (count_category_terms(a.content, category) for a in story.articles),
            default=0,
        )
        if mentions >= BODY_MENTION_THRESHOLD:
            return category

    return GENERAL_CATEGORY


def select_top_stories(
    stories: list[Story],
    count: int = 7,
    min_ai: int = 4,
    max_per_source: int = 0,
    *,
    metrics: RunMetrics | None = None,
) -> list[Story]:
    """Select the top ``count`` stories, guaranteeing a floor of AI coverage.

    Two preferences temper the raw ranking, and both yield rather than shorten
    an edition. Stories with an extracted body come first, because a story with
    no body cannot be summarized and one too many of those fails the publish
    gate — which is how the 2026-08-24 run died. And no outlet may hold more
    than ``max_per_source`` slots, because whoever supplies the strongest
    signal otherwise owns the page.

    The AI floor is a minimum, not a quota: a week where every top story is
    about AI publishes seven AI stories. Promotion only happens when the
    ranking falls short, and it displaces the weakest general stories rather
    than reordering the digest.
    """
    ranked = sorted(stories, key=lambda s: s.score, reverse=True)
    selected = _select_preferred(ranked, count, min_ai, max_per_source, metrics)
    return sorted(selected, key=lambda s: s.score, reverse=True)


def select_edition(
    candidates: list[Story],
    verdict: "editorial.EditorVerdict",
    count: int = 7,
    min_ai: int = 4,
    max_per_source: int = 0,
    *,
    metrics: RunMetrics | None = None,
) -> list[Story]:
    """Turn the editor's verdict into the edition, guards applied.

    The editor proposes; the guards dispose. Its picks lead, in print order,
    but they pass through the same rules as the mechanical path — bodyless
    stories yield to summarizable ones, no outlet exceeds the cap, and the AI
    floor holds — with the score ranking backfilling whatever the guards
    remove. The editor can reorder the page, not overrule its constraints.
    """
    picks = [candidates[pick.n - 1] for pick in verdict.picks]

    chosen = {id(s) for s in picks}
    pool = sorted(
        (s for s in candidates if id(s) not in chosen), key=lambda s: s.score, reverse=True
    )
    return _select_preferred(picks + pool, count, min_ai, max_per_source, metrics)


def _select_preferred(
    preferred: list[Story], count: int, min_ai: int, cap: int, metrics: RunMetrics | None
) -> list[Story]:
    count = min(count, len(preferred))
    ranked = sorted(preferred, key=_has_body, reverse=True)
    floor = min(count, min_ai, sum(s.category == AI_CATEGORY for s in ranked))
    selected, used_cap = _fill_selection(ranked, count, floor, cap)
    reasons = []
    if floor < min_ai:
        reasons.append("ai_floor_unavailable")
    if cap and used_cap > cap:
        reasons.append("source_cap_relaxed")
    if any(not _has_body(s) for s in selected):
        reasons.append("bodyless_backfill")
    if reasons:
        logging.info(f"Selection constraints: {', '.join(reasons)}.")
    if metrics is not None:
        baseline, _ = _fill_selection(ranked, count, 0, cap)
        metrics.ai_before_promotion = sum(s.category == AI_CATEGORY for s in baseline)
        metrics.ai_published = sum(s.category == AI_CATEGORY for s in selected)
        metrics.ai_promoted = max(0, metrics.ai_published - metrics.ai_before_promotion)
        metrics.selection_adjustments = reasons
    return selected


def _has_body(story: Story) -> bool:
    return any(a.content for a in story.articles)


def _story_source(story: Story) -> str:
    article = _representative_article(story)
    return article.source if article else ""


def _fill_selection(
    ranked: list[Story], count: int, floor: int, cap: int
) -> tuple[list[Story], int]:
    """Fill the edition and reachable AI floor, preferring bodies before a cap relaxation."""
    bodies = [s for s in ranked if _has_body(s)]
    pool = bodies if _can_fill(bodies, count, floor, count, Counter()) else ranked
    limit = min(cap or count, count)
    held: Counter[str] = Counter()
    # Keep a complete, summarizable edition when the body-only pool can
    # meet the floor. Relax the cap by the smallest amount needed to fill it.
    while not _can_fill(pool, count, floor, limit, held):
        limit += 1
    selected: list[Story] = []
    for n, story in enumerate(pool):
        if len(selected) == count:
            break
        source = _story_source(story)
        if held[source] >= limit:
            continue
        held[source] += 1
        remaining_ai = floor - (story.category == AI_CATEGORY)
        if _can_fill(pool[n + 1 :], count - len(selected) - 1, remaining_ai, limit, held):
            selected.append(story)
            floor = remaining_ai
        else:
            held[source] -= 1
    return selected, limit


def _can_fill(pool: list[Story], count: int, floor: int, cap: int, held: Counter[str]) -> bool:
    if floor > count:
        return False
    sources: Counter[str] = Counter()
    ai_sources: Counter[str] = Counter()
    for story in pool:
        source = _story_source(story)
        sources[source] += 1
        if story.category == AI_CATEGORY:
            ai_sources[source] += 1
    return (
        sum(min(n, cap - held[source]) for source, n in sources.items()) >= count
        and sum(min(n, cap - held[source]) for source, n in ai_sources.items()) >= floor
    )


def summarize_stories(
    stories: list[Story],
    summarizer: Summarizer,
    metrics: RunMetrics | None = None,
) -> list[Story]:
    """Generate a summary for each story.

    Every article in the cluster is a candidate, richest body first: summarizing
    only the first article meant one paywalled outlet sank the whole story.
    ``summary`` is left unset when nothing works, so the publish gate can see it.
    """
    record = metrics if metrics is not None else RunMetrics()
    if isinstance(summarizer, Summarizer):
        summarizer.budget.reset()
        record.record_model_budget("summarizer", summarizer)

    for story in stories:
        # Original reporting first, richest body first. An aggregator's page is
        # a list of other outlets' coverage, and asking a model to summarize
        # one produced a refusal on the live page.
        candidates = sorted(
            (a for a in story.articles if a.content),
            key=lambda a: (not a.aggregator, len(a.content or "")),
            reverse=True,
        )
        story.summary = None
        story.summary_evidence = None
        for article in candidates:
            body = article.content or ""
            excerpt = body
            if isinstance(summarizer, Summarizer):
                excerpt = summarizer.excerpt(body)
                summary = summarizer.summarize(
                    body, accept=partial(_acceptable_summary, story.title, excerpt)
                )
            else:
                summary = summarizer.summarize(body)
            if summary:
                story.summary = summary
                # Read the model straight after the call that answered, so an
                # implementation reporting its fallback is captured correctly.
                model = summarizer_model(summarizer)
                story.summary_evidence = SummaryEvidence(article.url, excerpt, model)
                record.summary_models[story.title] = model
                break
        if not story.summary:
            logging.warning(f"No summary produced for: {story.title}")

    record.summaries = sum(1 for s in stories if s.summary)
    record.summaries_failed = len(stories) - record.summaries
    logging.info(f"Generated summaries for {record.summaries}/{len(stories)} stories.")
    return stories


def _acceptable_summary(title: str, excerpt: str, summary: str) -> bool:
    return BLOCKING_CHECKS.isdisjoint(assess_summary(title, excerpt, summary).failed_checks)


def build_digest(
    config: Config,
    summarizer: Summarizer,
    now: datetime | None = None,
    parse: Callable[[str], Any] | None = None,
    download: Callable[[str], str] | None = None,
    hn_fetch: hn.JsonFetcher | None = None,
    search: discovery.SearchFn | None = None,
    editor: "editorial.Editor | None" = None,
    delay: float = 0.5,
    editions: list[dict[str, Any]] | None = None,
    metrics: RunMetrics | None = None,
) -> Digest:
    """Run every curation stage and return the stories to publish.

    Bodies are downloaded only for the candidate pool, after ranking: fetching
    every article of the week costs hundreds of requests to decide seven slots.

    ``editions`` is the published archive, used to keep a story that is still
    hot from running twice; the caller reads it so this stays free of the file
    system. ``metrics`` is filled in as the stages run — pass one to keep the
    record, or leave it unset and the run throws its measurements away.
    """
    now = now or datetime.now(UTC)
    record = metrics if metrics is not None else RunMetrics()

    with record.stage("fetch"):
        feed_articles = fetch_articles(config, now=now, parse=parse)
        hn_articles = hn.fetch_hn_articles(config, now=now, fetch=hn_fetch)
    record.articles_from_feeds = len(feed_articles)
    record.articles_from_hn = len(hn_articles)
    record.articles_before_dedupe = len(feed_articles) + len(hn_articles)

    with record.stage("dedupe"):
        articles = [
            a for a in dedupe_articles(feed_articles + hn_articles) if not roundup_title(a.title)
        ]
        hn.merge_hn_points(articles, hn_articles)
    record.articles_after_dedupe = len(articles)

    with record.stage("cluster"):
        stories = cluster_articles(articles)
    record.stories = len(stories)
    source_counts = [len({a.source for a in s.articles}) for s in stories]
    record.multi_source_stories = sum(1 for c in source_counts if c > 1)
    record.max_sources = max(source_counts, default=0)

    with record.stage("score"):
        stories = score_stories(stories, config, now=now)

    with record.stage("consensus"):
        consensus = discovery.fetch_consensus(config, now=now, search=search, metrics=record)
        missed = discovery.apply_consensus_boost(stories, consensus, config.weights.consensus)
        if consensus:
            stories.sort(key=lambda s: s.score, reverse=True)
    record.consensus_stories = len(consensus)
    record.consensus_matched = len(consensus) - len(missed)
    record.consensus_missed = [m.headline for m in missed]

    with record.stage("exclude_repeats"):
        ranked = drop_recently_published(
            stories,
            editions or [],
            now=now,
            lookback=timedelta(weeks=config.digest.repeat_lookback_weeks),
            keep_at_least=config.digest.story_count,
            metrics=record,
        )

    candidates = ranked[: config.digest.candidate_pool]

    with record.stage("extract"):
        candidate_articles = [a for s in candidates for a in s.articles]
        extract_content(candidate_articles, download=download, delay=delay)
    record.record_extraction(candidate_articles)
    candidates = _merge_event_coverage(candidates)
    record.candidate_stories = len(candidates)

    with record.stage("categorize"):
        candidates = categorize_stories(candidates)
    record.categories = dict(Counter(s.category for s in candidates))

    with record.stage("select"):
        verdict = None
        headlines: dict[int, str] = {}
        intro = None
        intro_evidence: tuple[EvidenceReference, ...] = ()
        if editor is not None:
            record.record_model_budget("editor", editor)
            verdict = editor.select(
                candidates,
                count=config.digest.story_count,
                min_ai=config.digest.min_ai_stories,
                max_per_source=config.digest.max_per_source,
            )
        if editor is not None and verdict is not None:
            selected = select_edition(
                candidates,
                verdict,
                count=config.digest.story_count,
                min_ai=config.digest.min_ai_stories,
                max_per_source=config.digest.max_per_source,
                metrics=record,
            )
            record.editor_used = True
            record.editor_model = editor.last_model or ""
            record.editor_completion_tokens = editor.last_completion_tokens
            record.editor_reasoning_tokens = editor.last_reasoning_tokens
            record.editor_max_tokens = editor.max_tokens
            picked = [id(candidates[p.n - 1]) for p in verdict.picks]
            final = [id(story) for story in selected]
            record.editor_overridden = len(set(final) - set(picked))
            intro_citations: dict[str, str] = {}
            intro_urls: dict[str, str] = {}
            for pick in verdict.picks:
                story = candidates[pick.n - 1]
                if id(story) in final:
                    headlines[id(story)] = pick.headline
                    url, excerpt = editorial.editor_source(story, config.editor.excerpt_chars)
                    citations = source_citations(url, excerpt)
                    editorial.fill_notes(story, pick, citations, dict.fromkeys(citations, url))
                    intro_citations.update(citations)
                    intro_urls.update(dict.fromkeys(citations, url))
            text, references = supported_analysis(
                verdict.intro,
                verdict.intro_evidence,
                intro_citations,
                limit=editorial.MAX_INTRO_CLAIMS,
            )
            intro = text or None
            intro_evidence = tuple(EvidenceReference(key, intro_urls[key]) for key in references)
        else:
            selected = select_top_stories(
                candidates,
                count=config.digest.story_count,
                min_ai=config.digest.min_ai_stories,
                max_per_source=config.digest.max_per_source,
                metrics=record,
            )

    digest = Digest(stories=selected, intro=intro, intro_evidence=intro_evidence)
    with record.stage("summarize"):
        digest.stories = summarize_stories(selected, summarizer, metrics=record)
    summaries = [sentence for story in selected for sentence in split_sentences(story.summary)]
    for story in selected:
        if story.why and any(
            repeats(story.why, sentence) for sentence in split_sentences(story.summary)
        ):
            story.why, story.why_evidence = None, ()
        if story.watch_next and any(
            repeats(story.watch_next, sentence) for sentence in split_sentences(story.summary)
        ):
            story.watch_next, story.watch_next_evidence = None, ()
    if digest.intro:
        kept = [
            (sentence, ref)
            for sentence, ref in zip(
                split_sentences(digest.intro), digest.intro_evidence, strict=True
            )
            if not any(repeats(sentence, summary) for summary in summaries)
        ]
        digest.intro = " ".join(sentence for sentence, _ in kept) or None
        digest.intro_evidence = tuple(ref for _, ref in kept)
    if isinstance(editor, editorial.Editor) and (
        not digest.intro or any(not s.why or not s.watch_next for s in selected)
    ):
        with record.stage("editorial_repair"):
            editor.repair(digest)
    if isinstance(editor, editorial.Editor) and editor.settings.review_model:
        with record.stage("editorial_review"):
            editor.review(digest, headlines)
        record.summaries = sum(bool(s.summary) for s in selected)
        record.summaries_failed = len(selected) - record.summaries
    return digest


def build_edition(
    stories: list[Story],
    week: str,
    now: datetime | None = None,
    intro: str | None = None,
    *,
    intro_evidence: tuple[EvidenceReference, ...] = (),
) -> dict[str, Any]:
    """Assemble the published JSON payload for one week."""
    now = now or datetime.now(UTC)
    entries = []

    for rank, story in enumerate(stories, start=1):
        main_article = _representative_article(story)
        evidence = story.summary_evidence
        sources = sorted({a.source for a in story.articles})
        entries.append({
            "rank": rank,
            "title": story.reviewed_headline
            or display_headline(story.title, main_article.source if main_article else ""),
            "source": main_article.source if main_article else "",
            "sources": sources,
            "source_count": len(sources),
            "url": article_url(main_article.url) if main_article else "",
            "category": story.category,
            "hn_points": main_article.hn_points if main_article else None,
            "score": round(story.score, 3),
            "summary": story.summary or "",
            "summary_source_url": article_url(evidence.url) if story.summary and evidence else "",
            "why": (story.why or "") if story.why_evidence else "",
            "watch_next": (story.watch_next or "") if story.watch_next_evidence else "",
            "consensus": story.consensus,
        })
        if len(sources) > 1:
            links: dict[str, str] = {}
            for article in story.articles:
                if url := article_url(article.url):
                    links.setdefault(article.source, url)
            if main_article and (url := article_url(main_article.url)):
                links[main_article.source] = url
            entries[-1]["source_urls"] = links
        if entries[-1]["title"] != story.title:
            entries[-1]["source_title"] = story.title
        if story.why and story.why_evidence:
            entries[-1]["why_evidence"] = [asdict(reference) for reference in story.why_evidence]

        if story.watch_next and story.watch_next_evidence:
            entries[-1]["watch_next_evidence"] = [
                asdict(reference) for reference in story.watch_next_evidence
            ]

    edition = {
        "week": week,
        "generated_at": now.isoformat(),
        "intro": (intro or "") if intro_evidence else "",
        "stories": entries,
    }
    if intro and intro_evidence:
        edition["intro_evidence"] = [asdict(reference) for reference in intro_evidence]
    return edition


def _representative_article(story: Story) -> Article | None:
    """Pick the article to link to: original reporting over an aggregator's
    rewrite, then the most traction, then the fullest body."""
    return representative_article(story.articles)


def save_edition(edition: dict[str, Any], data_dir: Path) -> tuple[Path, Path]:
    """Write the edition to ``latest.json`` and to a permanent archive copy."""
    return save_edition_json(edition, data_dir, "week")


def generate_site(
    editions: list[dict[str, Any]],
    output_dir: Path,
    template_dir: Path | None = None,
    static_dir: Path | None = None,
    site_url: str = DEFAULT_SITE_URL,
    *,
    previous_output_dir: Path | None = None,
) -> list[Path]:
    """Generate the weekly site, reusing unchanged dated pages from existing output."""
    if not editions:
        logging.warning("No editions to render; skipping site generation.")
        return []

    editions = sorted(editions, key=lambda e: e["week"], reverse=True)
    previous = previous_output_dir or output_dir
    written = render_edition_pages(
        editions,
        output_dir,
        previous,
        template_dir or PACKAGE_DIR / "templates",
        template_name="edition.html.jinja",
        date_field="week",
        section="Weekly Digest",
        site_url=site_url,
        metadata=_page_metadata,
    )
    written.extend(syndication.write_syndication(editions, output_dir, site_url))
    copy_assets(static_dir or PACKAGE_DIR / "static", output_dir, previous)
    logging.info(f"Generated {len(written)} pages in {output_dir}")
    return written


def _page_metadata(week: str, count: int, latest: bool) -> tuple[str, str]:
    return (
        "LastWeekIn.Tech" if latest else f"LastWeekIn.Tech — week ending {week}",
        f"The {count} most important tech and AI stories "
        f"of the week ending {week}, summarized with links to the original reporting.",
    )


def list_editions(data_dir: Path) -> list[dict[str, Any]]:
    """Return every archived edition, newest first."""
    return list_archive(data_dir, "week")
