"""Compare follow-up selection on the same live intake at a scheduled cutoff."""

import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from datetime import datetime
from functools import cache
from html import unescape
from pathlib import Path
from unittest.mock import patch

from lastweekintech import ai_daily, discovery, hn, pipeline, sources
from lastweekintech.briefer import Briefer, brief_source
from lastweekintech.config import get_config
from lastweekintech.metrics import RunMetrics
from lastweekintech.text import normalize_url


class BriefLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.reasons = Counter()

    def emit(self, record):
        if match := re.fullmatch(
            r"Briefer: candidate \d+ rejected because (.+)\.", record.getMessage()
        ):
            reason = re.sub(r"\bstory \d+ (?:sentence \d+ )?", "", match[1])
            self.reasons[reason] += 1


def cached_input(fetch):
    @cache
    def capture(url):
        try:
            return fetch(url)
        except Exception as exc:  # noqa: BLE001 - replay the same failed input too
            return exc

    def replay(url):
        result = capture(url)
        if isinstance(result, Exception):
            raise result
        return result

    return replay


def main():
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("The rollout check needs the scheduled model credential.")
    config = get_config()
    assert not config.ai_daily.follow_ups_enabled
    cutoff = datetime.fromisoformat(os.environ["CUTOFF"])
    label = cutoff.date().isoformat()
    archive = [item for item in ai_daily.list_ai_editions(Path("data")) if item["date"] < label]
    scratch = Path(os.environ["RUNNER_TEMP"])
    parse = cached_input(pipeline._parse_feed)
    download = cached_input(sources._download_page)
    fetch_consensus = discovery.fetch_consensus
    consensus_snapshot = None
    hn_snapshot = None

    def consensus(*args, **kwargs):
        nonlocal consensus_snapshot
        if consensus_snapshot is None:
            consensus_snapshot = fetch_consensus(*args, **kwargs)
        return deepcopy(consensus_snapshot)

    def hn_fetch(url, params):
        nonlocal hn_snapshot
        if hn_snapshot is None:
            try:
                hn_snapshot = hn._get_json(url, params)
            except Exception as exc:  # noqa: BLE001 - preserve the same intake failure
                hn_snapshot = exc
        if isinstance(hn_snapshot, Exception):
            raise hn_snapshot
        return deepcopy(hn_snapshot)

    briefer = Briefer(config.ai_daily.briefing)
    real_complete = briefer._complete
    model_calls = 0

    @cache
    def complete(model, payload, max_tokens):
        nonlocal model_calls
        model_calls += 1
        return real_complete(model, json.loads(payload), max_tokens)

    briefer._complete = lambda model, messages, max_tokens: complete(
        model, json.dumps(messages), max_tokens
    )
    real_brief = briefer.brief
    candidates_by_mode = {}

    def capture_candidates(candidates, *args, **kwargs):
        candidates_by_mode[mode] = [
            (normalize_url(article.url), bool(story.follow_up))
            for story in candidates
            if (article := brief_source(story.articles))
        ]
        return real_brief(candidates, *args, **kwargs)

    briefer.brief = capture_candidates
    logging.disable(logging.CRITICAL)
    result = {
        "cutoff_utc": cutoff.isoformat(),
        "scheduled_revision": os.environ["SCHEDULED_REVISION"],
        "minimum_stories": config.ai_daily.min_story_count,
    }
    for mode in ("baseline", "opt_in"):
        config.ai_daily.follow_ups_enabled = mode == "opt_in"
        record = RunMetrics(week=label, product="ai_daily")
        log = BriefLog()
        logger = logging.getLogger()
        logger.addHandler(log)
        # Capture only controlled diagnostics. Warnings can contain URL paths.
        previous_handlers = logger.handlers[:]
        logger.handlers = [log]
        logger.setLevel(logging.INFO)
        logging.disable(logging.NOTSET)
        calls_before = model_calls
        try:
            with patch.object(discovery, "fetch_consensus", side_effect=consensus):
                digest = ai_daily.build_ai_daily(
                    config,
                    briefer,
                    now=cutoff,
                    parse=parse,
                    download=download,
                    hn_fetch=hn_fetch,
                    editions=archive,
                    metrics=record,
                )
        finally:
            logging.disable(logging.CRITICAL)
            logger.handlers = [handler for handler in previous_handlers if handler is not log]
        problem = ai_daily.briefing_problem(digest.briefs, config.ai_daily)
        candidates = candidates_by_mode[mode]
        edition = ai_daily.build_ai_edition(
            digest.briefs, date=label, now=cutoff, intro=digest.intro
        )
        follow_ups = [story["follow_up"] for story in edition["stories"] if "follow_up" in story]
        mode_result = {
            "verified_sources": record.articles_after_dedupe,
            "candidate_count": len(candidates),
            "eligible_follow_ups": sum(flag for _, flag in candidates),
            "accepted_stories": len(digest.briefs),
            "selected_follow_ups": len(follow_ups),
            "gate_result": problem or "passed",
            "facts_rejected": dict(log.reasons),
            "model_attempts": [
                {"model": attempt.model, "outcome": attempt.outcome}
                for attempt in record.model_attempts.get("briefer", [])
            ],
            "fresh_model_calls": model_calls - calls_before,
            "scratch_render_passed": False,
        }
        result[mode] = mode_result
        if not problem:
            out = scratch / mode
            ai_daily.generate_ai_site([edition, *archive], out)
            home = (out / "ai/index.html").read_text()
            feed = ET.parse(out / "ai/feed.xml").getroot()  # noqa: S314 - generated locally
            atom = feed.findtext("{*}entry/{*}content", "")
            assert (out / "ai/archive" / f"{label}.html").is_file()
            for follow_up in follow_ups:
                relative = f"archive/{follow_up['previous_date']}.html"
                assert (out / "ai" / relative).is_file()
                assert f'href="{relative}"' in home
                assert f"{config.site_url.rstrip('/')}/ai/{relative}" in atom
                change = follow_up["what_changed"]
                assert change in unescape(home)
                assert change in unescape(atom)
            mode_result["scratch_render_passed"] = True
    result["same_candidates"] = candidates_by_mode["baseline"] == candidates_by_mode["opt_in"]
    report = json.dumps(result, indent=2)
    (scratch / "follow-up-rollout.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
