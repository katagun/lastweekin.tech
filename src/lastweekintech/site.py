"""Render the shared archive navigation and reuse valid dated pages."""

import calendar
import json
import shutil
from collections.abc import Callable
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, Template, TemplateNotFound, meta

from lastweekintech.publication import ARCHIVE_DIRNAME
from lastweekintech.syndication import with_safe_links

_CACHE_MARKER = b"\n<!-- archive-render "
RECENT_EDITION_COUNT = 7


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
    metadata: Callable[[str, int, bool], tuple[str, str]],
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
    years: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for label, issue in zip(labels, editions, strict=True):
        month = calendar.month_name[int(label[5:7])]
        lead = issue["stories"][0].get("title", "") if issue["stories"] else ""
        years.setdefault(label[:4], {}).setdefault(month, []).append((label, lead))

    output.mkdir(parents=True, exist_ok=True)
    archive = output / ARCHIVE_DIRNAME
    archive.mkdir(exist_ok=True)
    archive_index = archive / "index.html"
    archive_index.write_text(
        env.get_template("archive_index.html.jinja").render(
            years=years, section=section, daily=date_field == "date", site_url=site_url.rstrip("/")
        ),
        encoding="utf-8",
    )

    def context_for(i: int, *, is_latest: bool) -> dict[str, Any]:
        edition = editions[i]
        title, description = metadata(labels[i], len(edition["stories"]), is_latest)
        return {
            "edition": with_safe_links(edition),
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
