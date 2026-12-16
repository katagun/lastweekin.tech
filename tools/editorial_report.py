"""Build an offline editorial report from published editions and recorded attempts."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from jinja2 import Environment

from lastweekintech.openrouter import OPENROUTER_BASE_URL
from lastweekintech.quality import repeats, split_sentences
from lastweekintech.text import roundup_title

ROOT = Path(__file__).resolve().parents[1]


def _attempts(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("status") != "published":
        return []
    calls = []
    for stage, attempts in record.get("model_attempts", {}).items():
        for a in attempts:
            if a.get("provider") != OPENROUTER_BASE_URL:
                continue
            cost = a.get("cost")
            calls.append({
                "model": a["model"],
                "stage": a.get("stage") or stage,
                "outcome": a["outcome"],
                "cost": cost
                if type(cost) in (float, int) and math.isfinite(cost) and cost >= 0
                else None,
                "fallback": a.get("fallback"),
                "checked": a.get("fields_checked"),
                "approved": a.get("fields_approved"),
                "seconds": a.get("elapsed_seconds"),
            })
    return calls


def _flags(story: dict[str, Any]) -> list[str]:
    flags = []
    if roundup_title(story["title"]):
        flags.append("Roundup headline")
    facts = split_sentences(story.get("what_happened") or story.get("summary") or "")
    why = story.get("why") or story.get("why_it_matters") or ""
    watch = story.get("watch_next") or ""
    if any(repeats(why, fact) for fact in facts):
        flags.append("Repeated impact")
    if any(repeats(watch, other) for other in [*facts, why]):
        flags.append("Repeated watch")
    return flags


def report_rows(data: Path) -> list[dict[str, Any]]:
    rows = []
    for product, root in (("Weekly", data), ("AI Daily", data / "ai")):
        for path in sorted((root / "archive").glob("????-??-??.json")):
            edition = json.loads(path.read_text(encoding="utf-8"))
            stories = edition["stories"]
            rows.append({
                "date": path.stem,
                "product": product,
                "count": len(stories),
                "intro": bool(edition.get("intro")),
                "summary": sum(bool(s.get("what_happened") or s.get("summary")) for s in stories),
                "impact": sum(bool(s.get("why_it_matters") or s.get("why")) for s in stories),
                "watch": sum(bool(s.get("watch_next")) for s in stories)
                if product == "AI Daily" or any("watch_next" in s for s in stories)
                else None,
                "flags": [
                    f"{i}. {flag} · {s['title']}"
                    for i, s in enumerate(stories, 1)
                    for flag in _flags(s)
                ],
                "calls": _attempts(root / "runs" / path.name),
            })
    return sorted(rows, key=lambda row: row["date"], reverse=True)


def render(data: Path, output: Path) -> None:
    template = Path(__file__).with_suffix(".html.jinja").read_text(encoding="utf-8")
    html = Environment(autoescape=True).from_string(template).render(rows=report_rows(data))
    output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(ROOT / "data", parser.parse_args().output)
