"""Rolling news pages are discovery sources, never article evidence."""

import json
from datetime import timedelta

from conftest import NOW, make_article
from test_ai_daily import FakeBriefer, brief_pick, hn_hit, page, run, small_config

from lastweekintech.ai_daily import build_ai_edition
from lastweekintech.briefer import BriefVerdict
from lastweekintech.metrics import RunMetrics
from lastweekintech.sources import SourceCandidate, verify_daily_sources
from lastweekintech.text import normalize_url

INDEX = "https://publisher.com/ai-news-today"
STORY = "https://publisher.com/report"


def collection(url, items, *, referenced=False):
    listing = {"@type": "ItemList", "@id": "#news", "itemListElement": items}
    graph = [
        {
            "@type": ["WebPage", "CollectionPage"],
            "url": url,
            "dateModified": NOW.isoformat(),
            "mainEntity": {"@id": "#news"} if referenced else listing,
        }
    ]
    if referenced:
        graph.append(listing)
    # Neither an embedded article date nor page metadata should promote an index.
    graph.append({"@type": "NewsArticle", "url": STORY, "datePublished": NOW.isoformat()})
    markup = json.dumps({"@graph": graph})
    return page(
        url,
        "AI news today",
        published=NOW,
        body=(
            f'<script type="application/ld+json">{markup}</script>'
            "<p>The collection describes the latest developments in artificial intelligence.</p>"
        ),
    )


def verify(urls, download):
    return verify_daily_sources(
        [SourceCandidate(make_article(url=url), "search") for url in urls],
        NOW - timedelta(days=1),
        NOW,
        download=download,
        delay=0,
    )


def test_rolling_index_discovers_dated_articles_without_passing_on_its_signals(config):
    title = "Northstar releases a new inference accelerator"
    urls = [
        {"@type": "ListItem", "url": "/report"},
        {"item": {"@id": "/old"}},
        {"item": "/undated"},
    ]
    pages = {
        INDEX: collection(INDEX, urls),
        STORY: page(STORY, title, published=NOW - timedelta(hours=1)),
        "https://publisher.com/old": page(
            "https://publisher.com/old", "Old report", published=NOW - timedelta(days=3)
        ),
        "https://publisher.com/undated": page("https://publisher.com/undated", "No date"),
    }
    metrics = RunMetrics()
    briefer = FakeBriefer(BriefVerdict(picks=[brief_pick(1)]))
    config = small_config(config)
    assert not config.ai_daily.follow_ups_enabled
    digest = run(
        config,
        briefer,
        metrics=metrics,
        download=pages.__getitem__,
        hn_fetch=lambda *_: {"hits": [hn_hit("Rolling index", INDEX, 200)]},
        search=lambda *_: json.dumps([{"headline": title, "urls": [INDEX]}]),
        editions=[
            {"date": date, "stories": [{"url": INDEX, "title": "Earlier coverage"}]}
            for date in ("2026-08-08", "2026-08-07")
        ],
    )
    assert briefer.seen_candidates == [title]
    assert metrics.archived_source_matches == [
        {
            "url": INDEX,
            "previous_date": "2026-08-08",
            "channels": "hacker_news, search",
            "reason": "collection_page",
        }
    ]
    assert metrics.source_verification_rejected == {
        "hacker_news:collection_page": 1,
        "search:collection_page": 1,
        "collection:outside_window": 1,
        "collection:undated": 1,
    }
    [story] = build_ai_edition(digest.briefs, NOW.date().isoformat())["stories"]
    assert story["url"] == story["summary_source_url"] == STORY
    assert story["hn_points"] is None
    assert "follow_up" not in story
    [source] = story["source_verification"]
    assert source["timestamp_basis"] == "page_published"
    assert source["discoveries"][0]["channel"] == "collection"


def test_collection_expansion_is_bounded_same_publisher_and_one_hop():
    calls = []

    def download(url):
        calls.append(url)
        if url == INDEX:
            return collection(
                url,
                [
                    INDEX,
                    "#same",
                    "javascript:void(0)",
                    "https://other.com/news",
                    "https://[oops",
                    {"item": {"url": "/report"}},
                    STORY + "?utm_source=repeat",
                    "/another",
                    "/redirect",
                    "/nested",
                    "/over-limit",
                ],
                referenced=True,
            )
        if url.endswith("/nested"):
            return collection(url, ["/never"])
        if url.endswith("/redirect"):
            return page("https://other.com/report", "Wrong publisher", published=NOW)
        return page(url, "A new product reached customers across the world", published=NOW)

    result = verify([INDEX, STORY], download)
    assert sorted(calls) == sorted([
        INDEX,
        STORY,
        "https://publisher.com/another",
        "https://publisher.com/redirect",
        "https://publisher.com/nested",
    ])
    assert result.rejected == {
        "search:collection_page": 1,
        "collection:collection_page": 1,
        "collection:different_publisher": 1,
    }
    assert INDEX not in result.resolved
    assert {a.url for a in result.articles} == {STORY, "https://publisher.com/another"}


def test_extra_downloads_are_limited_across_collections():
    indexes = [f"{INDEX}-{n}" for n in range(6)]
    calls = []

    def download(url):
        calls.append(url)
        if url in indexes:
            return collection(url, [f"{url}/article-{i}" for i in range(4)])
        return page(url, "A dated story on a new AI model", published=NOW)

    result = verify(indexes, download)
    assert len(calls) == len(indexes) + 12
    assert len(result.articles) == 12


def test_collection_with_direct_feed_date_and_no_links_is_rejected():
    candidate = make_article(url=INDEX)
    candidate.published_at = NOW
    candidate.feed_origins = ("https://publisher.com/rss",)
    candidate.feed_date_basis = "feed_published"
    result = verify_daily_sources(
        [SourceCandidate(candidate, "feed")],
        NOW - timedelta(days=1),
        NOW,
        download=lambda url: collection(url, []),
    )
    assert result.articles == []
    assert result.rejected == {"feed:collection_page": 1}


def test_unrelated_collection_metadata_does_not_replace_a_real_article():
    markup = json.dumps({
        "@graph": [
            {"@type": "CollectionPage", "url": INDEX},
            {"@type": "NewsArticle", "url": STORY, "datePublished": NOW.isoformat()},
        ]
    })
    body = (
        f'<script type="application/ld+json">{markup}</script><p>A company published results.</p>'
    )
    result = verify([STORY], lambda url: page(url, "Research summary", body=body))
    assert result.resolved == {STORY: STORY}


def test_archive_diagnostics_separate_rejections_and_redirects_beyond_review_limit():
    urls = [f"https://publisher.com/u-{i}" for i in range(32)]
    secret = STORY + "?id=private#fragment"

    def download(url):
        if url == secret:
            raise OSError("cannot download")
        return page(
            STORY if url == INDEX else url, "Report", published=NOW if url == INDEX else None
        )

    result = verify([*urls, INDEX, secret], download)
    assert len(result.review) == 30
    prior = {
        normalize_url(key): "2026-08-01" for key in (urls[-1], INDEX, secret, STORY + "?id=other")
    }
    matches = result.archive_matches(prior)
    assert {m["url"]: m["reason"] for m in matches} == {
        INDEX: "redirected",
        STORY: "unavailable",
        urls[-1]: "undated",
    }
    assert len(matches) == 3
    assert "private" not in json.dumps(matches)
    assert "fragment" not in json.dumps(matches)


def test_dated_newsletter_is_discovery_only_even_with_article_schema():
    issue = "https://toolsift.ai/news/2026-12-13/"
    report = "https://reporter.com/news/training-pause"
    title = "Daily AI news, Sunday, 13 December 2026 | ToolSift.ai"
    pages = {
        issue: page(
            issue,
            title,
            published=NOW,
            structured=True,
            body=f"""
          <a href="/news/">Daily AI news</a>
          <a href="/news/audio/2026-12-13.mp3">Download</a>
          <a href="https://commons.example/File:photo.jpg">Credit</a>
          <aside><a href="/subscribe">Subscribe</a></aside>
          <p>The lead: a report on the future of training.</p>
          <a href="{report}">Read the report</a>
          <a href="{report}?utm_source=repeat">Duplicate</a>
          <a href="https://reporter.com/stale">Earlier report</a>
        """,
        ),
        report: page(report, "Investor calls for a pause in model training", published=NOW),
        "https://reporter.com/stale": page(
            "https://reporter.com/stale", "Older report", published=NOW - timedelta(days=2)
        ),
    }
    calls = []

    def download(url):
        calls.append(url)
        return pages[url]

    result = verify([issue], download)
    assert sorted(calls) == sorted(pages)
    assert result.rejected == {"search:collection_page": 1, "collection:outside_window": 1}
    assert result.resolved == {report: report}
    assert [a.source for a in result.articles] == ["reporter.com"]
