"""Replay AI Daily scoring and editorial checks against frozen, reviewed samples."""

import json
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from lastweekintech.config import Config, get_config
from lastweekintech.domain import Article, Story
from lastweekintech.pipeline import score_stories
from lastweekintech.quality import analysis_claim_supported, supported_editorial_prose

CORPUS = Path(__file__).with_name("ai_daily_replay.json")


def _ranked_selection(case: dict[str, Any], config: Config) -> list[str]:
    daily = config.ai_daily
    rank_config = replace(config, window_days=daily.window_days, hn=daily.hn, weights=daily.weights)
    by_url = {row["url"]: row for row in case["candidates"] if row["excerpt_sha256"]}
    stories = [
        Story(
            title=row["label"],
            articles=[
                Article(
                    title=row["label"],
                    url=url,
                    source=row["publisher"],
                    published_at=datetime.fromisoformat(row["published_at"]),
                    hn_points=row["hn_points"],
                )
            ],
        )
        for url, row in by_url.items()
    ]
    selected = []
    publishers: Counter[str] = Counter()
    for story in score_stories(stories, rank_config, now=datetime.fromisoformat(case["cutoff"])):
        article = story.articles[0]
        if daily.max_per_source and publishers[article.source] >= daily.max_per_source:
            continue
        publishers[article.source] += 1
        selected.append(by_url[article.url]["event"])
        if len(selected) == daily.story_count:
            break
    return selected if len(selected) >= daily.min_story_count else []


def _selection_metrics(case: dict[str, Any], config: Config) -> dict[str, Any]:
    ranked = _ranked_selection(case, config)
    archived = case["archived_events"]
    major = set(case["major_events"])
    seen = {row["event"] for row in case["candidates"] if row["excerpt_sha256"]}
    comparable_archived = [event for event in archived if event in seen]
    return {
        "held": not ranked,
        "ranked_picks": ranked,
        "ranked_major_recall": len(major.intersection(ranked)),
        "archived_major_recall": len(major.intersection(comparable_archived)),
        "major_event_count": len(major),
        "ranked_duplicate_events": len(ranked) - len(set(ranked)),
        "archived_duplicate_events": len(comparable_archived) - len(set(comparable_archived)),
        "archived_events_in_sample": len(comparable_archived),
        "archived_event_count": len(archived),
        "archived_choices_missing_from_ranked": sorted(set(comparable_archived) - set(ranked)),
    }


def _claim_metrics(claims: list[dict[str, Any]]) -> dict[str, list[str]]:
    false_accepts = []
    false_rejects = []
    for claim in claims:
        if claim.get("section") in {"why_it_matters", "watch_next"}:
            accepted = analysis_claim_supported(
                claim["text"], claim["evidence"], watch=claim["section"] == "watch_next"
            )
        else:
            accepted = bool(supported_editorial_prose(claim["text"], [claim["evidence"]]))
        if accepted and not claim["supported"]:
            false_accepts.append(claim["id"])
        elif not accepted and claim["supported"]:
            false_rejects.append(claim["id"])
    return {"false_accepts": false_accepts, "false_rejects": false_rejects}


def evaluate(corpus: dict[str, Any], config: Config) -> dict[str, Any]:
    return {
        "selection": {case["date"]: _selection_metrics(case, config) for case in corpus["cases"]},
        "claims": _claim_metrics(corpus["claims"]),
    }


def main() -> int:
    corpus = json.loads(CORPUS.read_bytes())
    actual = evaluate(corpus, get_config())
    print(json.dumps(actual, indent=2))
    if actual != corpus["expected"]:
        print("Replay metrics changed. Review the selected events and claim decisions.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
