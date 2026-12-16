"""Syndication artifacts for the published site: Atom feed, sitemap and robots.txt.

Stdlib only, on purpose: this runs in the same unattended GitHub Actions job as the
rest of the pipeline, and a feed generator is not worth a dependency.

Everything here is pure and offline — it turns already-published edition dicts into
files. The one rule that matters is escaping: story titles, summaries and URLs come
from third-party RSS feeds, so every interpolated value is escaped before it reaches
the document. XML is unforgiving in a way HTML is not — a single bare ``&`` in a
headline makes the whole feed unparsable and every subscriber silently loses the
site.
"""

import html
import logging
import re

# Used only to *build* documents, never to parse anything received from the
# network, so the XML-attack surface bandit warns about does not exist here.
import xml.etree.ElementTree as ET  # nosec B405
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from lastweekintech.text import article_url, summary_paragraphs

ATOM_NS = "http://www.w3.org/2005/Atom"
SITEMAP_NS = "http://www.sitemaps.org/schemas/sitemap/0.9"

FEED_FILENAME = "feed.xml"
SITEMAP_FILENAME = "sitemap.xml"
ROBOTS_FILENAME = "robots.txt"

SITE_TITLE = "LastWeekIn.Tech"
SITE_SUBTITLE = "The seven tech and AI stories that mattered last week."
SITE_AUTHOR = "LastWeekIn.Tech"

DEFAULT_FEED_LIMIT = 20

# Atom makes feed/updated mandatory, so a feed with no editions still needs a value.
# The epoch is deterministic (a clock read here would churn the file every run) and
# reads unambiguously as "nothing has been published yet".
_EPOCH = "1970-01-01T00:00:00Z"

# Characters XML 1.0 cannot represent at all, escaped or not. Feed-supplied text
# occasionally carries stray control bytes, and they would poison the document.
_INVALID_XML = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def write_feed(
    editions: list[dict[str, Any]],
    output_dir: Path,
    site_url: str,
    limit: int = DEFAULT_FEED_LIMIT,
    title: str = SITE_TITLE,
    subtitle: str = SITE_SUBTITLE,
    entry_title: Callable[[str], str] = lambda week: f"Week ending {week}",
    entry_kind: str = "edition",
) -> Path:
    """Write an Atom 1.0 feed with one entry per edition, newest first.

    The entry is the edition rather than the story: this is a weekly digest, and a
    reader subscribes to the week. Seven entries a week would also make every
    edition look like seven unrelated updates in a reader's timeline.

    ``title``/``subtitle``/``entry_title`` default to the weekly digest's own
    wording, so every existing call site is unaffected; a second feed for a
    different section of the site (see ``ai_daily.generate_ai_site``) passes
    its own. ``entry_kind`` likewise defaults to the weekly digest's prior,
    unqualified entry-id shape; a second feed sharing the same domain (AI
    Daily's is `/ai`-suffixed, but `_entry_id` only ever looked at the netloc)
    must pass a distinct value or its entry ids collide with the weekly
    feed's for the same date.
    """
    base = _site_base(site_url)
    ordered = _newest_first(editions)[: max(limit, 0)]

    root = ET.Element("feed", {"xmlns": ATOM_NS})
    _text(root, "title", title)
    _text(root, "subtitle", subtitle)
    _text(root, "id", f"{base}/")
    _text(root, "updated", max((_updated(edition) for edition in ordered), default=_EPOCH))
    ET.SubElement(
        root, "link", {"rel": "self", "type": "application/atom+xml", "href": _feed_url(base)}
    )
    ET.SubElement(root, "link", {"rel": "alternate", "type": "text/html", "href": f"{base}/"})
    _text(ET.SubElement(root, "author"), "name", SITE_AUTHOR)

    for edition in ordered:
        _append_entry(root, edition, base, entry_title, entry_kind)

    return _write_xml(root, output_dir / FEED_FILENAME)


def write_sitemap(editions: list[dict[str, Any]], output_dir: Path, site_url: str) -> Path:
    """Write a sitemap covering the homepage, archive index and every edition."""
    base = _site_base(site_url)
    ordered = _newest_first(editions)

    root = ET.Element("urlset", {"xmlns": SITEMAP_NS})
    # The index always shows the newest edition, so that is its last modification.
    _append_url(root, f"{base}/", _updated(ordered[0]) if ordered else None)
    if ordered:
        _append_url(root, f"{base}/archive/index.html", max(_updated(e) for e in ordered))
    for edition in ordered:
        _append_url(root, _page_url(base, edition), _updated(edition))

    return _write_xml(root, output_dir / SITEMAP_FILENAME)


def write_robots(output_dir: Path, site_url: str) -> Path:
    """Write root robots.txt with the weekly and AI Daily sitemaps."""
    base = _site_base(site_url)
    body = "\n".join([
        "User-agent: *",
        "Allow: /",
        "",
        f"Sitemap: {base}/{SITEMAP_FILENAME}",
        f"Sitemap: {base}/ai/{SITEMAP_FILENAME}",
        "",
    ])
    path = output_dir / ROBOTS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def write_syndication(
    editions: list[dict[str, Any]],
    output_dir: Path,
    site_url: str,
    limit: int = DEFAULT_FEED_LIMIT,
) -> list[Path]:
    """Write every syndication artifact; the single call the pipeline needs."""
    written = [
        write_feed(editions, output_dir, site_url, limit=limit),
        write_sitemap(editions, output_dir, site_url),
        write_robots(output_dir, site_url),
    ]
    logging.info(f"Wrote {len(written)} syndication files in {output_dir}")
    return written


def _append_entry(
    root: ET.Element,
    edition: dict[str, Any],
    base: str,
    entry_title: Callable[[str], str],
    entry_kind: str,
) -> None:
    week = _week(edition)
    page = _page_url(base, edition)

    entry = ET.SubElement(root, "entry")
    _text(entry, "title", entry_title(week))
    _text(entry, "id", _entry_id(base, week, entry_kind))
    _text(entry, "updated", _updated(edition))
    ET.SubElement(entry, "link", {"rel": "alternate", "type": "text/html", "href": page})
    # type="html" means the value is an escaped HTML fragment, which is what a
    # text node gives us for free: the serializer escapes it on the way out.
    _text(
        entry,
        "content",
        _stories_html(edition, base if entry_kind == "ai-daily" else ""),
        attrib={"type": "html"},
    )


def _append_url(root: ET.Element, loc: str, lastmod: str | None) -> None:
    url = ET.SubElement(root, "url")
    _text(url, "loc", loc)
    if lastmod:
        _text(url, "lastmod", lastmod)


def _stories_html(edition: dict[str, Any], ai_daily_base: str = "") -> str:
    """Render an edition's stories as an ordered list of escaped HTML."""
    items = []
    for story in _ranked(edition):
        title = _esc(story.get("title")) or "Untitled"
        url = _esc(article_url(story.get("url")))
        source = _esc(story.get("source"))
        summary = story.get("summary") or ""
        source_url = _esc(article_url(story.get("summary_source_url")))

        headline = f'<a href="{url}">{title}</a>' if url else title
        if source:
            headline += f" <em>&mdash; {source}</em>"
        body = f"<p>{headline}</p>"
        follow_up = story.get("follow_up") if ai_daily_base else None
        if isinstance(follow_up, dict):
            previous = follow_up.get("previous_date")
            changed = _esc(follow_up.get("what_changed"))
            if (
                changed
                and isinstance(previous, str)
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", previous)
            ):
                href = _esc(f"{ai_daily_base}/archive/{previous}.html")
                body += f"<p><strong>What changed</strong> {changed}</p>"
                body += f'<p><a href="{href}">Previously covered on {previous}</a></p>'
            else:
                follow_up = None
        if summary:
            paragraphs = summary_paragraphs(str(summary), daily=bool(ai_daily_base))
            body += "".join(f"<p>{_esc(paragraph)}</p>" for paragraph in paragraphs)
        if source_url and (summary or isinstance(follow_up, dict)):
            body += f'<p><a href="{source_url}">Read the source</a></p>'
        linked = {url, source_url}
        for field, label in (
            ("why_it_matters" if ai_daily_base else "why", "Why it matters"),
            ("watch_next", "What to watch"),
        ):
            evidence = story.get(f"{field}_evidence")
            if evidence and (analysis := _esc(story.get(field))):
                body += f"<p><strong>{label}</strong> {analysis}</p>"
                for cited in evidence_urls(evidence):
                    if (analysis_url := _esc(cited)) not in linked:
                        body += f'<p><a href="{analysis_url}">Read the analysis source</a></p>'
                        linked.add(analysis_url)
        items.append(f"<li>{body}</li>")

    intro = ""
    if edition.get("intro_evidence") and (text := _esc(edition.get("intro"))):
        intro = f"<p>{text}</p>"
        sources = intro_sources(edition)
        if sources:
            links = " · ".join(
                f'<a href="{_esc(url)}">{_esc(label)}</a>' for url, label in sources.items()
            )
            intro += f"<p>{links}</p>"
    return intro + "<ol>" + "".join(items) + "</ol>"


def evidence_urls(references: object) -> list[str]:
    if not isinstance(references, list):
        return []
    return list(
        dict.fromkeys(
            url
            for reference in references
            if isinstance(reference, dict) and (url := article_url(reference.get("url")))
        )
    )


def _hostname(url: str) -> str:
    host = (urlsplit(url).hostname or "").removeprefix("www.")
    return _PUBLICATIONS.get(host, host)


# Daily uses domains for publisher limits. Keep those identifiers in the
# archive, but use publication names where we know the masthead.
_PUBLICATIONS = {
    "ajaychavda.com": "Ajay Chavda",
    "androidpolice.com": "Android Police",
    "anthropic.com": "Anthropic",
    "arstechnica.com": "Ars Technica",
    "blog.google": "Google",
    "cryptography-letter.ai": "Cryptography researchers",
    "github.com": "GitHub",
    "openai.com": "OpenAI",
    "openface.co": "OpenFace",
    "bleepingcomputer.com": "BleepingComputer",
    "engadget.com": "Engadget",
    "extremetech.com": "ExtremeTech",
    "livemint.com": "Mint",
    "techcrunch.com": "TechCrunch",
    "techspot.com": "TechSpot",
    "thehackernews.com": "The Hacker News",
    "theregister.com": "The Register",
    "theverge.com": "The Verge",
    "tomshardware.com": "Tom's Hardware",
    "wired.com": "WIRED",
}


def _outlets(story: dict[str, Any]) -> dict[str, str]:
    """Older archives have names but only the headline outlet's link."""
    links = story.get("source_urls")
    urls = dict(links) if isinstance(links, dict) else {}
    verified = story.get("source_verification")
    if isinstance(verified, list):
        for report in verified:
            if isinstance(report, dict) and isinstance(publisher := report.get("publisher"), str):
                if url := article_url(report.get("url")):
                    urls.setdefault(publisher, url)
    outlets: dict[str, str] = {}
    for name in story.get("sources", []):
        url = article_url(story.get("url") if name == story.get("source") else urls.get(name))
        # Hacker News links to the submitted article, not its discussion.
        label = _hostname(url) if url and name == "Hacker News" else name
        label = _PUBLICATIONS.get(label, label)
        outlets[label] = url or outlets.get(label, "")
    return outlets


def intro_sources(edition: dict[str, Any]) -> dict[str, str]:
    labels = {
        url: name for story in edition["stories"] for name, url in _outlets(story).items() if url
    }
    return {
        url: labels.get(url) or _hostname(url)
        for url in evidence_urls(edition.get("intro_evidence"))
    }


def _story_view(story: dict[str, Any]) -> dict[str, Any]:
    reporting = article_url(story.get("summary_source_url"))
    analysis = evidence_urls(story.get("why_evidence")) + evidence_urls(
        story.get("watch_next_evidence")
    )
    outlets = _outlets(story)
    labels = {url: name for name, url in outlets.items() if url}
    # Lead with the cited reporting and analysis, then the other outlets.
    # Historical articles sometimes have a publisher name without a link.
    citations = {url: labels.get(url) or _hostname(url) for url in [reporting, *analysis] if url}
    if len(outlets) > 1 or not citations:
        citations.update(labels)
    return {
        **story,
        "url": article_url(story.get("url")),
        "summary_source_url": reporting,
        "outlets": outlets,
        "citations": citations,
        "analysis_urls": analysis,
        "unlinked_outlets": [
            name for name, url in outlets.items() if not url and name not in citations.values()
        ],
        "paragraphs": summary_paragraphs(
            str(story.get("what_happened", story.get("summary")) or ""),
            daily="what_happened" in story,
        ),
    }


def with_safe_links(edition: dict[str, Any]) -> dict[str, Any]:
    """Render historical story links through the same policy as new intake."""
    stories = [_story_view(story) for story in edition["stories"]]
    return {
        **edition,
        "intro_sources": intro_sources(edition),
        "outlet_count": len({outlet for story in stories for outlet in story["outlets"]}),
        "stories": stories,
    }


def _ranked(edition: dict[str, Any]) -> list[dict[str, Any]]:
    stories = edition.get("stories") or []
    return sorted(stories, key=lambda s: _rank(s))


def _rank(story: dict[str, Any]) -> int:
    rank = story.get("rank")
    return rank if isinstance(rank, int) else 0


def _esc(value: Any) -> str:
    """Escape a feed-supplied value for use in HTML text or an attribute value."""
    if value is None:
        return ""
    return html.escape(_INVALID_XML.sub("", str(value)), quote=True)


def _text(parent: ET.Element, tag: str, value: str, attrib: dict[str, str] | None = None) -> None:
    element = ET.SubElement(parent, tag, attrib or {})
    element.text = value


def _site_base(site_url: str) -> str:
    """Normalise the configured site URL to an origin with no trailing slash."""
    return site_url.strip().rstrip("/")


def _feed_url(base: str) -> str:
    return f"{base}/{FEED_FILENAME}"


def _page_url(base: str, edition: dict[str, Any]) -> str:
    return f"{base}/archive/{_week(edition)}.html"


def _entry_id(base: str, week: str, entry_kind: str = "edition") -> str:
    """Build a tag: URI for the edition.

    A tag: URI stays valid if the site ever moves path or protocol, which a page URL
    would not; feed readers key on the id and would show every entry again.

    ``entry_kind`` distinguishes feeds that share a domain: the tag authority is
    built from the URL's netloc alone (see ``_site_base``), so a path-suffixed
    site_url like AI Daily's `/ai` does not change it, and without a distinct
    ``entry_kind`` two feeds would emit identical ids for the same date.
    """
    authority = urlsplit(base).netloc or base
    return f"tag:{authority},{week}:{entry_kind}/{week}"


def _week(edition: dict[str, Any]) -> str:
    return str(edition.get("week") or "")


def _newest_first(editions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(editions, key=_week, reverse=True)


def _updated(edition: dict[str, Any]) -> str:
    """Return the edition's timestamp as RFC 3339 UTC, which Atom requires.

    Archived editions carry a ``Z`` suffix while a fresh ``build_edition`` writes
    ``+00:00``; both parse, and anything unusable falls back to the week itself so a
    malformed archive entry cannot break the whole feed.
    """
    # A corrected issue keeps the original curation cutoff for source dating.
    raw = str(edition.get("revised_at") or edition.get("generated_at") or "")
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        return f"{_week(edition) or '1970-01-01'}T00:00:00Z"

    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_xml(root: ET.Element, path: Path) -> Path:
    ET.indent(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path
