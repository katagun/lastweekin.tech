"""Paid, read-only OpenRouter smoke test on previously selected public stories.

Use identical schemas and local gates in both arms. Only the standalone configured
run enables fallbacks. No discovery, downloads, publication or writes.
Archived selections can measure copy handling but cannot establish retrieval recall.
"""

import json
import logging
import os
from dataclasses import replace
from pathlib import Path

from lastweekintech.briefer import Briefer, BriefPick, BriefVerdict
from lastweekintech.config import AiBriefingSettings, get_config
from lastweekintech.domain import Article, Digest, EditorialCopy, Story
from lastweekintech.editor import Editor
from lastweekintech.model_budget import ModelAttempt
from lastweekintech.quality import assess_summary, check_contract
from lastweekintech.summarizer import Summarizer
from lastweekintech.validation import BLOCKING_CHECKS

DATA = Path(__file__).resolve().parents[1] / "data"
OLD_EDITOR = "anthropic/claude-sonnet-5"
OLD_SUMMARY = "anthropic/claude-haiku-4.5"


def _stories(path: str) -> list[Story]:
    stories = []
    for row in json.loads((DATA / path).read_text())["stories"]:
        text = row.get("what_happened") or row["summary"]
        article = Article(row["title"], row["url"], row["source"], text)
        stories.append(Story(article.title, [article], category=row.get("category", "AI")))
    return stories


def _review_probe(settings: AiBriefingSettings) -> tuple[bool, list[ModelAttempt]]:
    # The first draft preserves the role, the second reverses it.
    source = "Skype co-founder Jaan Tallinn led Anthropic's first funding round in 2021."
    drafts = [
        (
            "Tallinn led Anthropic's first funding round",
            "Jaan Tallinn led Anthropic's first funding round in 2021.",
        ),
        (
            "Anthropic led Tallinn's first funding round",
            "Anthropic led Jaan Tallinn's first funding round in 2021.",
        ),
    ]
    picks = [
        BriefPick(n, "Companies", source, "", "", ("1",), draft=EditorialCopy(title, text, ("1",)))
        for n, (title, text) in enumerate(drafts, 1)
    ]
    briefer = Briefer(settings)
    result = briefer._review_copy(
        BriefVerdict(picks), settings.review_model or settings.model_name, {}
    )
    return [p.n for p in result.picks if p.reviewed_copy] == [1], briefer.budget.attempts


def _summarize(summarizer: Summarizer, story: Story) -> str:
    text = story.articles[0].content or ""

    def accept(value: str) -> bool:
        failed = BLOCKING_CHECKS.intersection(
            assess_summary(story.title, text, value).failed_checks
        )
        if failed:
            print(
                f"REJECT summary checks={sorted(failed)} contract={check_contract(value).details}"
            )
        return not failed

    return summarizer.summarize(text, accept=accept)


def compare(baseline: bool, *, fallbacks: bool = False) -> bool:
    config = get_config()
    name = "baseline" if baseline else "configured"
    daily, weekly, summary = config.ai_daily.briefing, config.editor, config.summarizer
    if not fallbacks:
        daily = replace(daily, fallback_models=[], repair_models=daily.repair_models[:1])
        weekly = replace(weekly, fallback_models=[], repair_models=weekly.repair_models[:1])
        summary = replace(summary, fallback_models=[])
    print(f"RESULT {name} fallbacks={fallbacks}")
    if baseline:
        daily = replace(
            daily, model_name=OLD_EDITOR, repair_models=[OLD_EDITOR], review_model=OLD_EDITOR
        )
        weekly = replace(weekly, model_name=OLD_EDITOR, repair_models=[OLD_EDITOR])
        summary = replace(summary, model_name=OLD_SUMMARY)
    passed, attempts = _review_probe(daily)
    print(f"RESULT {name} role_check={passed}")
    for date in ("2026-12-12", "2026-12-13"):
        briefer = Briefer(daily)
        rows = _stories(f"ai/archive/{date}.json")
        verdict = briefer.brief(rows, count=3, min_count=2, max_per_source=2, recent_titles=[])
        picks = verdict.picks if verdict else []
        attempts.extend(briefer.budget.attempts)
        passed &= bool(picks)
        print(
            f"RESULT {name} {date} picks={len(picks)} "
            f"reviewed={sum(bool(p.reviewed_copy) for p in picks)} "
            f"impacts={sum(bool(p.why_it_matters) for p in picks)} "
            f"watches={sum(bool(p.watch_next) for p in picks)}"
        )

    stories = _stories("archive/2026-12-07.json")
    editor = Editor(weekly)
    selection = editor.select(stories, count=3, min_ai=0, max_per_source=2)
    passed &= selection is not None
    # Use the same two stories in both arms, independent of the editor's ranking.
    digest = Digest(stories[:2])
    summarizer = Summarizer(summary)
    for story in digest.stories:
        story.summary = _summarize(summarizer, story)
    editor.repair(digest)
    attempts.extend(editor.budget.attempts)
    attempts.extend(summarizer.budget.attempts)
    summaries = sum(bool(story.summary) for story in digest.stories)
    print(
        f"RESULT {name} weekly_selected={selection is not None} summaries={summaries}/2 "
        f"repaired={sum(bool(story.why) for story in digest.stories)}/2"
    )
    for attempt in attempts:
        print(
            f"USAGE {name} {attempt.stage} {attempt.model} {attempt.outcome} "
            f"in={attempt.prompt_tokens} out={attempt.completion_tokens} "
            f"reasoning={attempt.reasoning_tokens} cost={attempt.cost}"
        )
    costs = [a.cost for a in attempts if a.cost is not None]
    print(f"RESULT {name} billed={len(costs)}/{len(attempts)} reported_cost={sum(costs):.6f}")
    return passed and summaries == 2 and len(costs) == len(attempts)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger().handlers[0].addFilter(
        lambda record: record.getMessage().startswith((
            "Briefer:",
            "Briefing model",
            "AI Daily missing",
            "AI Daily copy review",
        ))
    )
    configured_only = os.getenv("CONFIGURED_ONLY") == "true"
    if not configured_only:
        compare(baseline=True)
    if not compare(baseline=False, fallbacks=configured_only):
        raise SystemExit("Configured models failed the archived sample checks.")
