"""Compare follow-up selection on the same live intake at a scheduled cutoff."""

import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from functools import cache
from html import unescape
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from lastweekintech import ai_daily, discovery, hn, pipeline, sources
from lastweekintech.briefer import Briefer, brief_source
from lastweekintech.config import get_config
from lastweekintech.metrics import RunMetrics
from lastweekintech.quality import split_sentences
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


def verify_render(output, edition_date, follow_ups, site_url):
    section = output / "ai"
    home = (section / "index.html").read_text(encoding="utf-8")
    dated = (section / "archive" / f"{edition_date}.html").read_text(encoding="utf-8")
    feed = ET.parse(section / "feed.xml").getroot()  # noqa: S314 - generated locally
    atom = feed.findtext("{*}entry/{*}content", "")
    for follow_up in follow_ups:
        relative = f"archive/{follow_up['previous_date']}.html"
        assert (section / relative).is_file()
        for rendered, href in (
            (home, relative),
            (dated, f"../{relative}"),
            (atom, f"{site_url.rstrip('/')}/ai/{relative}"),
        ):
            assert re.search(rf'<a href="{re.escape(href)}"\s*>\s*Previously covered', rendered), (
                f"Missing follow-up link to {relative}"
            )
            assert follow_up["what_changed"] in unescape(rendered)


class FollowUpDiagnostics:
    """Keep redacted matches in the artifact and aggregate counts in public logs."""

    def __init__(self, archive):
        self.prior = {}
        for edition in sorted(archive, key=lambda item: item["date"]):
            for story in edition["stories"]:
                if key := normalize_url(story.get("url", "")):
                    self.prior[key] = (edition, story)
        self.counts = Counter()
        self.matches = []
        self.rejected = Counter()

    def observe_verification(self, candidates, verified):
        incoming = {normalize_url(candidate.article.url) for candidate in candidates}
        accepted = {normalize_url(article.url) for article in verified.articles}
        if hasattr(verified, "archive_matches"):
            # Include articles reached through a collection in the intake totals.
            incoming.update(verified.outcomes)
            self.matches = verified.archive_matches({
                url: edition["date"] for url, (edition, _) in self.prior.items()
            })
        else:
            # Older scheduled revisions only retained a limited review sample.
            # Never infer an individual rejection from aggregate counts.
            review = {normalize_url(row["url"]): row["reason"] for row in verified.review}
            for key in sorted(self.prior.keys() & incoming):
                clean = urlsplit(key)._replace(query="", fragment="").geturl()
                channels = sorted({
                    c.channel for c in candidates if normalize_url(c.article.url) == key
                })
                if key in verified.resolved:
                    reason = "verified" if verified.resolved[key] == key else "redirected"
                elif key in accepted:
                    reason = "verified"
                else:
                    reason = review.get(key, "unrecorded")
                self.matches.append({
                    "url": clean,
                    "channels": ", ".join(channels),
                    "previous_date": self.prior[key][0]["date"],
                    "reason": reason,
                })
        self.counts["intake_matching_archived_urls"] = len(self.prior.keys() & incoming)
        self.counts["verified_matching_archived_urls"] = len(self.prior.keys() & accepted)

    def observe_ranked(self, stories):
        for story in stories:
            article = brief_source(story.articles)
            if article is None or (prior := self.prior.get(normalize_url(article.url))) is None:
                continue
            self.counts["ranked_stories_with_matching_source"] += 1
            if story.follow_up:
                self.counts["eligible_before_shortlist"] += 1
            else:
                self.rejected[self.rejection_reason(article, *prior)] += 1

    @staticmethod
    def rejection_reason(article, edition, earlier_story):
        update = article.verification.update if article.verification else None
        if update is None:
            return "no_verified_update_note"
        if not update.sentence:
            return "no_update_claim"
        generated = sources._timestamp(edition.get("generated_at"))
        midnight = datetime.fromisoformat(edition["date"]).replace(tzinfo=UTC)
        if generated is None or generated <= midnight:
            return "unknown_prior_publication_time"
        if update.earliest_at <= generated:
            return "update_not_after_earlier_coverage"
        summary = earlier_story.get("what_happened") or earlier_story.get("summary")
        if not isinstance(summary, str) or not split_sentences(summary):
            return "no_prior_claim_to_compare"
        return "rejected_by_novelty_check"

    def report(self, shortlisted):
        return {
            "intake_matching_archived_urls": self.counts["intake_matching_archived_urls"],
            "verified_matching_archived_urls": self.counts["verified_matching_archived_urls"],
            "ranked_stories_with_matching_source": self.counts[
                "ranked_stories_with_matching_source"
            ],
            "ranked_follow_up_rejections": dict(sorted(self.rejected.items())),
            "eligible_before_shortlist": self.counts["eligible_before_shortlist"],
            "eligible_below_shortlist": self.counts["eligible_before_shortlist"] - shortlisted,
            "eligible_on_shortlist": shortlisted,
        }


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
    verify_sources = ai_daily.verify_daily_sources
    drop_repeats = ai_daily.drop_recently_published

    def observe_verification(candidates, *args, **kwargs):
        verified = verify_sources(candidates, *args, **kwargs)
        follow_up_diagnostics.observe_verification(candidates, verified)
        return verified

    def observe_ranking(stories, *args, **kwargs):
        # Follow-ups have already been attached by the production decision path.
        if config.ai_daily.follow_ups_enabled:
            follow_up_diagnostics.observe_ranked(stories)
        return drop_repeats(stories, *args, **kwargs)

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
        follow_up_diagnostics = FollowUpDiagnostics(archive)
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
            with (
                patch.object(discovery, "fetch_consensus", side_effect=consensus),
                patch.object(ai_daily, "verify_daily_sources", side_effect=observe_verification),
                patch.object(ai_daily, "drop_recently_published", side_effect=observe_ranking),
            ):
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
        eligible_on_shortlist = sum(flag for _, flag in candidates)
        mode_result = {
            "verified_sources": record.articles_after_dedupe,
            "candidate_count": len(candidates),
            "eligible_follow_ups": eligible_on_shortlist,
            "accepted_stories": len(digest.briefs),
            "selected_follow_ups": len(follow_ups),
            "previous_coverage_dates": sorted({item["previous_date"] for item in follow_ups}),
            "gate_result": problem or "passed",
            "facts_rejected": dict(log.reasons),
            "model_attempts": [
                {"model": attempt.model, "outcome": attempt.outcome}
                for attempt in record.model_attempts.get("briefer", [])
            ],
            "fresh_model_calls": model_calls - calls_before,
            "scratch_render_passed": False,
        }
        if config.ai_daily.follow_ups_enabled:
            mode_result["follow_up_diagnostics"] = follow_up_diagnostics.report(
                eligible_on_shortlist
            )
        result[mode] = mode_result
        if not problem:
            out = scratch / mode
            ai_daily.generate_ai_site([edition, *archive], out, site_url=config.site_url)
            verify_render(out, label, follow_ups, config.site_url)
            mode_result["scratch_render_passed"] = True
    result["same_candidates"] = candidates_by_mode["baseline"] == candidates_by_mode["opt_in"]
    save_report(result, follow_up_diagnostics.matches, scratch)


def save_report(result, matches, scratch):
    # The artifact is short-lived. Keep the job log free of URLs.
    print(json.dumps(result, indent=2))
    report = {**result, "archived_source_matches": matches}
    (scratch / "follow-up-rollout.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
