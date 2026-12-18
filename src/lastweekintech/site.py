"""Render the shared archive navigation and reuse valid dated pages."""

import calendar
import json
import shutil
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from textwrap import shorten
from typing import Any

from jinja2 import Environment, FileSystemLoader, Template, TemplateNotFound, meta

from lastweekintech.publication import ARCHIVE_DIRNAME
from lastweekintech.syndication import with_safe_links

_CACHE_MARKER = b"\n<!-- archive-render "
RECENT_EDITION_COUNT = 7


def _collection(
    title: str, description: str, url: str, items: list[tuple[str, str]]
) -> dict[str, Any]:
    """Describe the visible list with permanent destinations, including on the homepage."""
    return {
        "@context": "https://schema.org",
        "@type": "CollectionPage",
        "name": title,
        "description": description,
        "url": url,
        "inLanguage": "en",
        "mainEntity": {
            "@type": "ItemList",
            "numberOfItems": len(items),
            "itemListElement": [
                {"@type": "ListItem", "position": i, "name": name, "url": href}
                for i, (name, href) in enumerate(items, 1)
            ],
        },
    }


def render_edition_pages(
    editions: list[dict[str, Any]],
    output: Path,
    previous: Path,
    templates: Path,
    *,
    template_name: str,
    date_field: str,
    section: str,
    site_url: str,
) -> list[Path]:
    """Render the homepage, archive index and dated edition pages in descending date order."""
    loader = FileSystemLoader([templates, Path(__file__).with_name("templates")])
    env = Environment(
        loader=loader,
        # These HTML templates also have a .jinja suffix.
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    template = env.get_template(template_name)
    template_key = _template_key(env, loader, template_name)
    labels = [edition[date_field] for edition in editions]
    site_url = site_url.rstrip("/")
    daily = date_field == "date"
    views = [with_safe_links(edition) for edition in editions]
    stories = []
    topics = set()
    issues = []
    years: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for label, issue in zip(labels, views, strict=True):
        month = calendar.month_name[int(label[5:7])]
        lead = issue["stories"][0].get("title", "") if issue["stories"] else ""
        issues.append((f"{label} — {lead}", f"{site_url}/archive/{label}.html"))
        for position, story in enumerate(issue["stories"], 1):
            topic = story.get("theme" if daily else "category")
            if not isinstance(topic, str):
                topic = ""
            if topic:
                topics.add(topic)
            outlets = list(dict.fromkeys([*story["citations"].values(), *story["outlets"]]))
            stories.append([label, position, story["title"], topic, ", ".join(outlets)])
        years.setdefault(label[:4], {}).setdefault(month, []).append((label, lead))

    output.mkdir(parents=True, exist_ok=True)
    archive = output / ARCHIVE_DIRNAME
    archive.mkdir(exist_ok=True)
    archive_index = archive / "index.html"
    archive_title = f"{section} archive — LastWeekIn.Tech"
    archive_description = (
        f"Search {len(stories)} stories in {len(labels)} editions of {section} by headline, "
        "topic, source or date. Browse past editions by month."
    )
    archive_index.write_text(
        env.get_template("archive_index.html.jinja").render(
            years=years,
            section=section,
            daily=daily,
            site_url=site_url,
            search_index=stories,
            topics=sorted(topics),
            page_title=archive_title,
            description=archive_description,
            structured_data=_collection(
                archive_title, archive_description, f"{site_url}/archive/index.html", issues
            ),
        ),
        encoding="utf-8",
    )

    def context_for(i: int, *, is_latest: bool) -> dict[str, Any]:
        edition = views[i]
        label = labels[i]
        dated = f"{site_url}/archive/{label}.html"
        url = f"{site_url}/" if is_latest else dated
        stamp = label if daily else f"week ending {label}"
        title = (
            f"{section} — {stamp} | LastWeekIn.Tech"
            if not is_latest
            else f"{section} | LastWeekIn.Tech"
        )
        headlines = [story["title"] for story in edition["stories"]]
        # Prefer complete headlines to a fragment at the end of a search snippet.
        prefix = f"{section} — {stamp}." if is_latest else f"{stamp.capitalize()} in {section}."
        description = prefix
        for headline in headlines[:3]:
            candidate = description + (" " if description == prefix else " · ") + headline
            if len(candidate) > 160:
                if description == prefix:
                    description = shorten(candidate, width=160, placeholder="…")
                break
            description = candidate
        schema = _collection(
            title,
            description,
            url,
            [(name, f"{dated}#story-{n}") for n, name in enumerate(headlines, 1)],
        )
        if edition.get("generated_at"):
            schema["datePublished"] = edition["generated_at"]
        if edition.get("revised_at"):
            schema["dateModified"] = edition["revised_at"]
        return {
            "edition": edition,
            "structured_data": schema,
            "root": "" if is_latest else "../",
            "is_latest": is_latest,
            "site_url": site_url,
            "page_title": title,
            "description": description,
            "newer_edition": labels[i - 1] if i else None,
            "older_edition": labels[i + 1] if i + 1 < len(labels) else None,
            "recent_editions": labels[1 : RECENT_EDITION_COUNT + 1] if is_latest else [],
        }

    home = output / "index.html"
    home.write_text(template.render(**context_for(0, is_latest=True)), encoding="utf-8")
    written = [home, archive_index]
    for i, label in enumerate(labels):
        name = f"{label}.html"
        path = archive / name
        _render_dated_page(
            template,
            template_key,
            context_for(i, is_latest=False),
            path,
            previous / ARCHIVE_DIRNAME / name,
        )
        written.append(path)
    return written


def _template_key(env: Environment, loader: FileSystemLoader, name: str) -> bytes | None:
    """Include the renderer version and every static import or include used by this page."""
    sources = {}
    pending = [name]
    while pending:
        current = pending.pop()
        if current in sources:
            continue
        try:
            source, _, _ = loader.get_source(env, current)
        except TemplateNotFound:
            # An optional include may not exist in a custom template directory.
            return None
        sources[current] = source
        for reference in meta.find_referenced_templates(env.parse(source)):
            if reference is None:
                return None
            pending.append(reference)
    return sha256(json.dumps([version("Jinja2"), sources], sort_keys=True).encode()).digest()


def _render_dated_page(
    template: Template,
    template_key: bytes | None,
    context: dict[str, Any],
    target: Path,
    previous: Path,
) -> None:
    if template_key is None:
        rendered = template.render(**context)
        target.unlink(missing_ok=True)
        target.write_text(rendered, encoding="utf-8")
        return

    inputs = sha256(template_key + json.dumps(context).encode()).hexdigest().encode()
    # The body checksum catches a truncated or otherwise damaged cached page.
    if previous.is_file():
        old = previous.read_bytes()
        html, marker, check = old.rpartition(_CACHE_MARKER)
        if marker and check == _page_check(inputs, html):
            _reuse(previous, target)
            return

    html = template.render(**context).encode()
    target.unlink(missing_ok=True)
    target.write_bytes(html + _CACHE_MARKER + _page_check(inputs, html))


def _page_check(inputs: bytes, html: bytes) -> bytes:
    return inputs + b" " + sha256(html).hexdigest().encode() + b" -->\n"


def copy_assets(static_dir: Path, output: Path, previous: Path, *, section: str = "") -> None:
    for asset in sorted(static_dir.glob("*")):
        if asset.is_file():
            override = static_dir / section / asset.name
            if section and override.is_file():
                asset = override
            old = previous / asset.name
            target = output / asset.name
            if old.is_file() and old.read_bytes() == asset.read_bytes():
                _reuse(old, target)
            else:
                target.unlink(missing_ok=True)
                shutil.copy2(asset, target)


def _reuse(source: Path, target: Path) -> None:
    if target.exists() and target.samefile(source):
        return
    target.unlink(missing_ok=True)
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copy2(source, target)
