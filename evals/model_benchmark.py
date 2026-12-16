"""Paid, read-only OpenRouter smoke test on previously selected public stories.

Use identical schemas and local gates in both arms. Only the standalone configured
run enables fallbacks. No discovery, downloads, publication or writes.
Archived selections can measure copy handling but cannot establish retrieval recall.
"""

import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path

from lastweekintech.briefer import Briefer, BriefPick, BriefVerdict
from lastweekintech.config import AiBriefingSettings, get_config
from lastweekintech.domain import Article, Digest, EditorialCopy, Story, SummaryEvidence
from lastweekintech.editor import Editor
from lastweekintech.model_budget import ModelAttempt
from lastweekintech.quality import assess_summary, check_contract, split_sentences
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


REPAIR_DATES = ("2026-11-23", "2026-11-30", "2026-12-07")
REPAIR_MODELS = (OLD_EDITOR, "anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5")


@dataclass
class RepairScore:
    offered: int = 0
    local: int = 0
    approved: int = 0
    intros: int = 0
    watches: int = 0
    cost: float = 0
    judge_cost: float = 0
    seconds: float = 0


def _repair_sample(date: str) -> Digest:
    # Hold the summary fixed across arms and leave the remaining sentences for context.
    digest = Digest(_stories(f"archive/{date}.json")[:3])
    for story in digest.stories:
        article = story.articles[0]
        excerpt = article.content or ""
        story.summary = split_sentences(excerpt)[0]
        story.summary_evidence = SummaryEvidence(article.url, excerpt, "archive")
    return digest


def compare_repairs() -> bool:
    """Compare deployed model controls without sharing drafts, fallbacks or budgets."""
    settings = get_config().editor
    scores = {model: RepairScore() for model in REPAIR_MODELS}
    complete = True
    for date in REPAIR_DATES:
        for model, score in scores.items():
            editor = Editor(replace(settings, repair_models=[model], fallback_models=[]))
            digest = _repair_sample(date)
            score.offered += len(digest.stories)
            editor.repair(digest)
            local = sum(bool(s.why) for s in digest.stories)
            score.local += local
            editor.review(digest)
            kept = sum(bool(s.why) for s in digest.stories)
            score.approved += kept
            score.watches += sum(bool(s.watch_next) for s in digest.stories)
            score.intros += int(bool(digest.intro))
            attempts = editor.budget.attempts
            stages = [a.stage for a in attempts]
            complete &= stages[:2] == ["weekly_repair", "weekly_final_review"]
            complete &= stages[2:] in ([], ["note_retry"], ["note_retry", "note_review"])
            complete &= all(
                a.cost is not None and a.outcome in ("accepted", "rejected") for a in attempts
            )
            complete &= any(a.fields_approved is not None for a in attempts)
            for a in attempts:
                if a.stage in ("weekly_repair", "note_retry"):
                    score.cost += a.cost or 0
                    score.seconds += a.elapsed_seconds
                else:
                    score.judge_cost += a.cost or 0
            print(f"REPAIR {date} {model} local={local} approved={kept} intro={bool(digest.intro)}")
    for model, score in scores.items():
        print(
            f"SCORE {model} approved={score.approved}/{score.offered} local={score.local} "
            f"watches={score.watches}/{score.offered} intros={score.intros}"
            f" cost={score.cost:.6f} judge={score.judge_cost:.6f} "
            f"seconds={score.seconds:.1f}"
        )
    return complete and any(s.approved for s in scores.values())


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
    impacts = watches = reviewed = 0
    for date in ("2026-12-12", "2026-12-13"):
        briefer = Briefer(daily)
        rows = _stories(f"ai/archive/{date}.json")
        verdict = briefer.brief(rows, count=3, min_count=2, max_per_source=2, recent_titles=[])
        picks = verdict.picks if verdict else []
        attempts.extend(briefer.budget.attempts)
        passed &= bool(picks)
        impacts += sum(bool(p.why_it_matters) for p in picks)
        watches += sum(bool(p.watch_next) for p in picks)
        reviewed += sum(bool(p.reviewed_copy) for p in picks)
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
        article = story.articles[0]
        story.summary_evidence = SummaryEvidence(
            article.url, article.content or "", summarizer.last_model or ""
        )
    editor.repair(digest)
    editor.review(digest)
    passed &= any(s.why for s in digest.stories) and any(s.watch_next for s in digest.stories)
    passed &= impacts > 0 and watches > 0 and reviewed > 0
    attempts.extend(editor.budget.attempts)
    attempts.extend(summarizer.budget.attempts)
    summaries = sum(bool(story.summary) for story in digest.stories)
    print(
        f"RESULT {name} weekly_selected={selection is not None} summaries={summaries}/2 "
        f"repaired={sum(bool(story.why) for story in digest.stories)}/2 "
        f"watches={sum(bool(story.watch_next) for story in digest.stories)}/2"
    )
    for attempt in attempts:
        print(
            f"USAGE {name} {attempt.stage} {attempt.model} {attempt.outcome} "
            f"in={attempt.prompt_tokens} out={attempt.completion_tokens} "
            f"reasoning={attempt.reasoning_tokens} cost={attempt.cost}"
        )
    costs = [a.cost for a in attempts if a.cost is not None]
    print(f"RESULT {name} billed={len(costs)}/{len(attempts)} reported_cost={sum(costs):.6f}")
    final = [a for a in attempts if a.stage.endswith("_final_review")]
    passed &= len(final) == 3 and all(a.fields_approved is not None for a in final)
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
    if os.getenv("REPAIRS_ONLY") == "true":
        raise SystemExit(0 if compare_repairs() else 1)
    configured_only = os.getenv("CONFIGURED_ONLY") == "true"
    if not configured_only and not compare(baseline=True):
        print("RESULT baseline did not pass all quality checks")
    if not compare(baseline=False, fallbacks=configured_only):
        raise SystemExit("Configured models failed the archived sample checks.")
