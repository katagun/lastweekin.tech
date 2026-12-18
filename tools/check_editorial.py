"""Flag omissions and selection problems in the two latest published editions."""

import json
import os
from itertools import combinations
from pathlib import Path
from typing import Any

from lastweekintech.config import get_config
from lastweekintech.pipeline import _HeadlineIndex, _primary_cve
from lastweekintech.publication import validate_reader_copy
from lastweekintech.quality import repeats
from lastweekintech.text import contains_ai_terms, normalize_url


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def issues(edition: dict[str, Any], *, daily: bool) -> list[str]:
    config = get_config()
    minimum, maximum = (
        (config.ai_daily.min_story_count, config.ai_daily.story_count)
        if daily
        else (config.digest.story_count,) * 2
    )
    problems = []
    if not _text(edition.get("intro")):
        problems.append("Missing introduction")
    stories = edition.get("stories")
    if not isinstance(stories, list) or not all(isinstance(s, dict) for s in stories):
        return [*problems, "Invalid story list"]
    if not minimum <= len(stories) <= maximum:
        problems.append(f"Unexpected story count ({len(stories)})")
    try:
        validate_reader_copy(edition)
    except ValueError as exc:
        problems.append(str(exc))
    titles = [_text(s.get("title")) for s in stories]
    accounts = [_text(s.get("what_happened" if daily else "summary")) for s in stories]
    urls = [normalize_url(_text(s.get("url"))) for s in stories]
    leads = [f"{t} {a}" for t, a in zip(titles, accounts, strict=True)]
    for i, story in enumerate(stories):
        prefix = f"Story {i + 1}"
        if not titles[i] or not accounts[i] or not urls[i]:
            problems.append(f"{prefix} missing headline, account or source")
        if daily and not contains_ai_terms(leads[i]):
            problems.append(f"{prefix} has weak AI relevance")
        for key, label in (
            ("why_it_matters" if daily else "why", "Why it matters"),
            ("watch_next", "What to watch"),
        ):
            refs = story.get(f"{key}_evidence")
            if not _text(story.get(key)):
                problems.append(f"{prefix} missing {label}")
            elif (
                not isinstance(refs, list)
                or not refs
                or not all(
                    _text(ref)
                    if daily
                    else isinstance(ref, dict)
                    and _text(ref.get("evidence_id"))
                    and normalize_url(_text(ref.get("url")))
                    for ref in refs
                )
            ):
                problems.append(f"{prefix} missing evidence for {label}")

    index = _HeadlineIndex(titles)
    for i, j in combinations(range(len(stories)), 2):
        a, b = _primary_cve(leads[i]), _primary_cve(leads[j])
        related = (
            a == b
            if a and b
            else (
                bool(titles[i] and titles[j] and index.same_story(titles[i], titles[j]))
                or bool(accounts[i] and accounts[j] and repeats(accounts[i], accounts[j]))
            )
        )
        if related or (urls[i] and urls[i] == urls[j]):
            problems.append(f"Possible duplicate stories {i + 1} and {j + 1}")
    return problems


def check(root: Path) -> int:
    lines = ["## Publication checks"]
    failed = False
    for name, daily, path in (
        ("Weekly Digest", False, "data/latest.json"),
        ("AI Daily", True, "data/ai/latest.json"),
    ):
        try:
            edition = json.loads((root / path).read_text(encoding="utf-8"))
            problems = (
                issues(edition, daily=daily) if isinstance(edition, dict) else ["Invalid edition"]
            )
        except (OSError, ValueError):
            problems = ["Unable to read edition"]
        if not problems:
            lines.append(f"- {name} passed")
        for problem in problems:
            failed = True
            print(f"::error file={path},title={name}::{problem}")
            lines.append(f"- {name} — {problem}")
    report = "\n".join(lines) + "\n"
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(report)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(check(Path(".")))
