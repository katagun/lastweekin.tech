"""Hacker News signal via the Algolia search API.

Community traction is the pipeline's only measure of importance that is not a
proxy (breadth of coverage) or a tiebreaker (recency), so it is worth getting
from the API rather than scraping points out of feed titles — hnrss headlines
never carried them, which left the signal dead.
"""

import logging
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import requests

from lastweekintech.config import Config
from lastweekintech.domain import Article, as_utc
from lastweekintech.text import article_url, normalize_url

HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search_by_date"
HN_ITEM_URL = "https://news.ycombinator.com/item?id={}"
HN_SOURCE = "Hacker News"
REQUEST_TIMEOUT = 20

JsonFetcher = Callable[[str, dict[str, Any]], dict[str, Any]]


def build_search_params(config: Config, now: datetime | None = None) -> dict[str, Any]:
    """Build the Algolia query for stories in the window above the point threshold."""
    now = as_utc(now or datetime.now(UTC))
    end = int(now.timestamp())
    cutoff = end - config.window_days * 86400
    return {
        "tags": "story",
        "numericFilters": (
            f"created_at_i>{cutoff},created_at_i<={end},points>={config.hn.min_points}"
        ),
        "hitsPerPage": config.hn.limit,
    }


def parse_hits(hits: object) -> list[Article]:
    """Convert Algolia hits into Articles."""
    if not isinstance(hits, list):
        logging.warning("Ignoring a malformed Hacker News hit list.")
        return []
    articles = []
    rejected: Counter[str] = Counter()
    for item in hits:
        title = item.get("title") if isinstance(item, dict) else None
        if not isinstance(title, str) or not title.strip():
            rejected["missing title or invalid record"] += 1
            continue

        url = item.get("url")
        object_id = item.get("objectID")
        discussion_url = (
            HN_ITEM_URL.format(object_id)
            if isinstance(object_id, str) and object_id.isascii() and object_id.isdigit()
            else ""
        )
        url = article_url(url or discussion_url)
        if not url:
            rejected["invalid link"] += 1
            continue

        created = item.get("created_at_i")
        points = item.get("points")
        try:
            if (created is not None and type(created) is not int) or (
                points is not None and type(points) is not int
            ):
                raise ValueError("expected integer metadata")
            published_at = datetime.fromtimestamp(created, tz=UTC) if created is not None else None
        except (OverflowError, OSError, ValueError):
            rejected["invalid timestamp or points"] += 1
            continue
        articles.append(
            Article(
                title=title.strip(),
                url=url,
                source=HN_SOURCE,
                published_at=published_at,
                hn_points=points or 0,
                hn_discussion_url=discussion_url,
            )
        )
    if rejected:
        logging.info(f"Skipped Hacker News hits: {dict(rejected)}")
    return articles


def fetch_hn_articles(
    config: Config,
    now: datetime | None = None,
    fetch: JsonFetcher | None = None,
) -> list[Article]:
    """Fetch the week's Hacker News stories above ``hn.min_points``."""
    if not config.hn.enabled:
        return []

    fetch = fetch or _get_json
    now = as_utc(now or datetime.now(UTC))
    try:
        payload = fetch(HN_SEARCH_URL, build_search_params(config, now))
    except Exception as exc:  # noqa: BLE001 - a dead HN API must not kill the run
        logging.error(f"Hacker News lookup failed, continuing without it: {exc}")
        return []

    start = now - timedelta(days=config.window_days)
    articles = [
        article
        for article in parse_hits(payload.get("hits") if isinstance(payload, dict) else None)
        if (article.hn_points or 0) >= config.hn.min_points
        and (article.published_at is None or start <= article.published_at <= now)
    ]
    logging.info(
        f"Fetched {len(articles)} Hacker News stories above {config.hn.min_points} points."
    )
    return articles


def merge_hn_points(articles: list[Article], hn_articles: list[Article]) -> list[Article]:
    """Attach Hacker News points to the same story as covered by other outlets."""
    points_by_url: dict[str, int] = {}
    for article in hn_articles:
        key = normalize_url(article.url)
        if key:
            points_by_url[key] = max(points_by_url.get(key, 0), article.hn_points or 0)

    matched = 0
    for article in articles:
        points = points_by_url.get(normalize_url(article.url))
        if points is None:
            continue
        if article.hn_points is None or points > article.hn_points:
            article.hn_points = points
        matched += 1

    logging.info(f"Matched Hacker News traction to {matched} articles.")
    return articles


def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()
