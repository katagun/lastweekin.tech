"""Orchestration for AI Daily: a second, independent pipeline.

Reuses the weekly digest's feed intake, clustering and scoring with a
24-hour window and daily-tuned HN thresholds. Verifies linked articles before
ranking. No mechanical category filter narrows the candidate pool (a chip
export-control story would be tagged Hardware or Policy, not AI, so
the briefing model selects from a broad pool). Selected stories must make
the AI connection visible in their headline or cited facts.
``briefer.Briefer`` selects the day's stories, writes their factual accounts
and fills gaps in the intro and analysis from cited evidence.
"""

import dataclasses
import logging
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from lastweekintech import discovery, hn, syndication
from lastweekintech.briefer import (
    MAX_ANALYSIS_CLAIMS,
    MAX_INTRO_CLAIMS,
    Briefer,
    BriefPick,
    BriefVerdict,
    brief_editorial_citations,
    brief_evidence_problem,
    brief_source,
    cited_update,
    within_publisher_cap,
)
from lastweekintech.config import AiBriefingSettings, AiDailySettings, Config
from lastweekintech.domain import (
    AiBrief,
    AiDigest,
    Article,
    EarlierCoverage,
    EvidenceReference,
    Story,
    as_utc,
)
from lastweekintech.evidence import supported_analysis, supported_note
from lastweekintech.metrics import RunMetrics
from lastweekintech.pipeline import (
    PACKAGE_DIR,
    cluster_articles,
    drop_recently_published,
    fetch_articles,
    score_stories,
)
from lastweekintech.publication import list_archive, save_edition_json
from lastweekintech.quality import (
    factual_claim_supported,
    split_sentences,
)
from lastweekintech.site import copy_assets, render_edition_pages
from lastweekintech.sources import (
    SourceCandidate,
    SourceDownload,
    publisher_domain,
    search_citations,
    verify_daily_sources,
)
from lastweekintech.text import article_url, contains_ai_terms, display_headline, normalize_url

AI_DAILY_SUBDIR = "ai"
DEFAULT_SITE_URL = "https://lastweekin.tech"


def build_ai_daily(
    config: Config,
    briefer: Briefer,
    now: datetime | None = None,
    parse: Callable[[str], Any] | None = None,
    download: SourceDownload | None = None,
    hn_fetch: hn.JsonFetcher | None = None,
    search: discovery.SearchFn | None = None,
    delay: float = 0.5,
    editions: list[dict[str, Any]] | None = None,
    metrics: RunMetrics | None = None,
) -> AiDigest:
    """Run the daily AI curation stages and return the day's briefing.

    ``editions`` is the AI Daily archive (not the weekly one), used both to
    keep already-published stories out of the candidate pool and to tell the
    briefer what was recently covered, so it can distinguish a rehash from a
    material update.
    """
    now = as_utc(now or datetime.now(UTC))
    record = metrics if metrics is not None else RunMetrics(product="ai_daily")
    daily_config = dataclasses.replace(
        config,
        window_days=config.ai_daily.window_days,
        hn=config.ai_daily.hn,
        weights=config.ai_daily.weights,
    )

    with record.stage("fetch"):
        feed_articles = fetch_articles(
            daily_config, now=now, parse=parse, include_recent_updates=True
        )
        hn_articles = hn.fetch_hn_articles(daily_config, now=now, fetch=hn_fetch)
    record.articles_from_feeds = len(feed_articles)
    record.articles_from_hn = len(hn_articles)
    with record.stage("consensus"):
        consensus = discovery.fetch_consensus(
            daily_config,
            now=now,
            search=search,
            prompt_template=discovery.AI_DAILY_PROMPT_TEMPLATE,
            metrics=record,
        )
    search_sources = [
        SourceCandidate(Article(title="", url=url, source=""), "search")
        for entry in consensus
        for url in search_citations(entry.urls)
    ]
    sources = [
        *(SourceCandidate(article, "feed") for article in feed_articles),
        *(SourceCandidate(article, "hacker_news") for article in hn_articles),
        *search_sources,
    ]
    record.articles_before_dedupe = len(sources)
    with record.stage("verify_sources"):
        verified = verify_daily_sources(
            sources,
            now - timedelta(days=daily_config.window_days),
            now,
            download=download,
            delay=delay,
            aggregator_domains=frozenset(
                publisher_domain(feed.url) for feed in config.feeds if feed.aggregator
            ),
        )
    record.articles_after_dedupe = len(verified.articles)
    record.source_verification_rejected = verified.rejected
    record.source_review = verified.review
    prior_dates: dict[str, str] = {}
    for key, published, _, _ in _archive_entries(editions or [], now.date()):
        prior_dates[key] = max(prior_dates.get(key, ""), published.isoformat())
    record.archived_source_matches = verified.archive_matches(prior_dates)
    record.source_publishers = dict(Counter(article.source for article in verified.articles))
    logging.info(
        "AI Daily verified %d sources. Rejected: %s", len(verified.articles), verified.rejected
    )

    with record.stage("rank"):
        stories = score_stories(cluster_articles(verified.articles), daily_config, now=now)
        record.stories = len(stories)
        missed = _boost_corroborated(
            stories, consensus, verified.resolved, daily_config.weights.consensus
        )
        stories.sort(key=lambda story: story.score, reverse=True)
    record.consensus_stories = len(consensus)
    record.consensus_matched = len(consensus) - len(missed)
    record.consensus_missed = [entry.headline for entry in missed]

    with record.stage("exclude_repeats"):
        if config.ai_daily.follow_ups_enabled:
            _attach_follow_ups(stories, editions or [], now.date())
        ranked = drop_recently_published(
            stories,
            editions or [],
            now=now,
            lookback=timedelta(days=config.ai_daily.repeat_lookback_days),
            keep_at_least=config.ai_daily.story_count,
            date_field="date",
            metrics=record,
            is_follow_up=lambda story: story.follow_up is not None,
        )

    candidates = ranked[: config.ai_daily.candidate_pool]
    record.candidate_stories = len(candidates)
    record.record_extraction([a for s in candidates for a in s.articles])

    recent_titles = _recent_titles(editions or [], now, config.ai_daily.repeat_lookback_days)
    record.record_model_budget("briefer", briefer)
    with record.stage("brief"):
        verdict = briefer.brief(
            candidates,
            count=config.ai_daily.story_count,
            min_count=config.ai_daily.min_story_count,
            max_per_source=config.ai_daily.max_per_source,
            recent_titles=recent_titles,
        )
    if verdict is None:
        logging.error("No AI Daily briefing model produced a usable verdict; nothing to publish.")
        return AiDigest(briefs=[], intro=None)

    briefs = select_ai_daily_edition(candidates, verdict)
    intro_citations: dict[str, str] = {}
    intro_urls: dict[str, str] = {}
    for brief in briefs:
        article = brief_source(brief.articles)
        if article is not None:
            citations = brief_editorial_citations(
                brief.title, article, config.ai_daily.briefing.excerpt_chars
            )
            intro_citations.update(citations)
            intro_urls.update(dict.fromkeys(citations, article_url(article.url)))
    intro, references = supported_analysis(
        verdict.intro,
        verdict.intro_evidence,
        intro_citations,
        limit=MAX_INTRO_CLAIMS,
        exclude=tuple(
            sentence for brief in briefs for sentence in split_sentences(brief.what_happened)
        ),
    )
    return AiDigest(
        briefs=briefs,
        intro=intro or None,
        intro_evidence=tuple(EvidenceReference(key, intro_urls[key]) for key in references),
    )


def _boost_corroborated(
    stories: list[Story],
    consensus: list[discovery.ConsensusStory],
    resolved: dict[str, str],
    weight: float,
) -> list[discovery.ConsensusStory]:
    """Award corroboration only when two distinct publishers report the same story."""
    missed = []
    for entry in consensus:
        citations = {resolved.get(normalize_url(url)) for url in search_citations(entry.urls)}
        match = next(
            (
                story
                for story in stories
                if _distinct_reporting(
                    a for a in story.articles if normalize_url(a.url) in citations
                )
            ),
            None,
        )
        if match is None:
            missed.append(entry)
        elif not match.consensus:
            match.consensus = True
            match.score += weight
    return missed


def _distinct_reporting(citations: Iterable[Article]) -> bool:
    articles = list(citations)
    publishers = {a.source for a in articles}
    bodies = {" ".join((a.content or "").casefold().split()) for a in articles}
    return len(publishers) >= 2 and len(bodies) >= 2


def _archive_entries(
    editions: list[dict[str, Any]], edition_date: date
) -> Iterable[tuple[str, date, dict[str, Any], dict[str, Any]]]:
    """Use the same earlier documents for intake diagnostics and follow-up eligibility."""
    for edition in editions:
        if not isinstance(edition, dict):
            continue
        label = edition.get("date")
        published = _parse_date(label)
        if published is None or label != published.isoformat() or published >= edition_date:
            continue
        entries = edition.get("stories")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict) and (key := normalize_url(entry.get("url", ""))):
                yield key, published, edition, entry


def _attach_follow_ups(
    stories: list[Story], editions: list[dict[str, Any]], edition_date: date
) -> None:
    """Allow a repeat when the same article documents a later development."""
    prior: dict[str, list[tuple[EarlierCoverage, datetime | None]]] = {}
    for key, published, edition, entry in _archive_entries(editions, edition_date):
        try:
            generated = datetime.fromisoformat(str(edition.get("generated_at", "")))
        except ValueError:
            generated = None
        # A midnight placeholder on an old archive does not establish when
        # we covered the story.
        if (
            generated is None
            or generated.tzinfo is None
            or generated <= datetime.combine(published, time.min, tzinfo=UTC)
        ):
            generated = None
        summary = entry.get("what_happened") or entry.get("summary")
        coverage = EarlierCoverage(
            published.isoformat(), summary if isinstance(summary, str) else ""
        )
        prior.setdefault(key, []).append((coverage, generated))

    for story in stories:
        article = brief_source(story.articles)
        if not article or not article.verification or not (update := article.verification.update):
            continue
        if not update.sentence or not (matches := prior.get(normalize_url(article.url))):
            continue
        earlier, generated = max(matches, key=lambda match: match[0].date)
        if generated is None or update.earliest_at <= generated:
            continue
        if split_sentences(earlier.summary) and not any(
            factual_claim_supported(update.sentence, claim)
            for previous, _ in matches
            for claim in split_sentences(previous.summary)
        ):
            story.follow_up = earlier


def select_ai_daily_edition(candidates: list[Story], verdict: BriefVerdict) -> list[AiBrief]:
    """Turn the briefer's verdict into the day's briefs, in its chosen order.

    Unlike the weekly editor, there is no mechanical fallback ranking to
    reorder into: ``Briefer.brief()`` already rejects any verdict that breaks
    the source cap or the pick-count floor/ceiling before this is ever
    called, so every pick here is already valid to publish as-is.
    """
    return [_to_ai_brief(candidates[pick.n - 1], pick) for pick in verdict.picks]


def _to_ai_brief(story: Story, pick: BriefPick) -> AiBrief:
    return AiBrief(
        title=story.title,
        reviewed_copy=pick.reviewed_copy,
        articles=story.articles,
        theme=pick.theme,
        what_happened=pick.what_happened,
        why_it_matters=pick.why_it_matters,
        watch_next=pick.watch_next,
        score=story.score,
        what_happened_evidence=pick.what_happened_evidence,
        follow_up=story.follow_up,
        why_it_matters_evidence=pick.why_it_matters_evidence,
        watch_next_evidence=pick.watch_next_evidence,
    )


def briefing_problem(briefs: list[AiBrief], settings: AiDailySettings) -> str | None:
    minimum = settings.min_story_count
    maximum = settings.story_count
    if not minimum <= len(briefs) <= maximum:
        return f"expected {minimum} to {maximum} stories, got {len(briefs)}"
    problem = brief_evidence_problem(
        (
            (brief.title, brief.articles, brief.what_happened, brief.what_happened_evidence)
            for brief in briefs
        ),
        settings.briefing.excerpt_chars,
    )
    if problem:
        return problem
    if any(
        brief.follow_up
        and not cited_update(brief.articles, brief.what_happened, brief.what_happened_evidence)
        for brief in briefs
    ):
        return "a follow-up needs a factual claim citing its dated update"
    if not within_publisher_cap((brief.articles for brief in briefs), settings.max_per_source):
        return f"more than {settings.max_per_source} stories from the same publisher"
    return None


def build_ai_edition(
    briefs: list[AiBrief],
    date: str,
    now: datetime | None = None,
    intro: str | None = None,
    *,
    excerpt_chars: int = AiBriefingSettings.excerpt_chars,
    intro_evidence: tuple[EvidenceReference, ...] = (),
) -> dict[str, Any]:
    """Assemble the published JSON payload for one day's AI briefing."""
    now = now or datetime.now(UTC)
    entries = []

    for rank, brief in enumerate(briefs, start=1):
        main_article = brief_source(brief.articles)
        url = article_url(main_article.url) if main_article else ""
        sources = sorted({a.source for a in brief.articles})
        citations = brief_editorial_citations(brief.title, main_article, excerpt_chars)
        title = display_headline(brief.title, main_article.source if main_article else "")
        summary = brief.what_happened
        copy = brief.reviewed_copy
        if (
            copy
            and contains_ai_terms(f"{copy.headline or title} {copy.summary}")
            and copy.evidence == brief.what_happened_evidence
            and all(ref in citations for ref in copy.evidence)
        ):
            title, summary = copy.headline or title, copy.summary
        facts = tuple(split_sentences(summary))
        why, why_references = supported_note(
            brief.why_it_matters,
            brief.why_it_matters_evidence,
            citations,
            limit=MAX_ANALYSIS_CLAIMS,
            exclude=facts,
        )
        watch, watch_references = supported_note(
            brief.watch_next,
            brief.watch_next_evidence,
            citations,
            limit=MAX_ANALYSIS_CLAIMS,
            watch=True,
            exclude=(*facts, why),
        )
        entry = {
            "rank": rank,
            "title": title,
            "source": main_article.source if main_article else "",
            "sources": sources,
            "source_count": len(sources),
            "url": url,
            "theme": brief.theme,
            "hn_points": main_article.hn_points if main_article else None,
            "score": round(brief.score, 3),
            "what_happened": summary,
            "why_it_matters": why,
            "watch_next": watch,
            # The shared Atom renderer reads the factual account from summary.
            "summary": summary,
            "summary_source_url": url if brief.what_happened else "",
        }
        if title != brief.title:
            entry["source_title"] = brief.title
        if brief.what_happened_evidence:
            entry["what_happened_evidence"] = list(brief.what_happened_evidence)
        if why_references:
            entry["why_it_matters_evidence"] = list(why_references)
        if watch_references:
            entry["watch_next_evidence"] = list(watch_references)
        if brief.follow_up and (
            change := cited_update(
                brief.articles, brief.what_happened, brief.what_happened_evidence
            )
        ):
            entry["follow_up"] = {
                "previous_date": brief.follow_up.date,
                "what_changed": change[0],
                "evidence_id": change[1],
            }
        if verified := [
            {
                "url": article.url,
                "publisher": article.verification.publisher,
                "timestamp": article.published_at.isoformat(),
                "timestamp_basis": article.verification.timestamp_basis,
                "discoveries": [
                    dataclasses.asdict(item) for item in article.verification.discoveries
                ],
            }
            for article in brief.articles
            if article.verification and article.published_at
        ]:
            entry["source_verification"] = verified
        entries.append(entry)

    edition = {
        "date": date,
        "generated_at": now.isoformat(),
        "intro": (intro or "") if intro_evidence else "",
        "stories": entries,
    }
    if intro and intro_evidence:
        edition["intro_evidence"] = [dataclasses.asdict(reference) for reference in intro_evidence]
    return edition


def save_ai_edition(edition: dict[str, Any], data_dir: Path) -> tuple[Path, Path]:
    """Write the edition to ``data_dir/ai/latest.json`` and its archive copy."""
    return save_edition_json(edition, data_dir / AI_DAILY_SUBDIR, "date")


def list_ai_editions(data_dir: Path) -> list[dict[str, Any]]:
    """Return every archived AI Daily edition, newest first."""
    return list_archive(data_dir / AI_DAILY_SUBDIR, "date")


def _recent_titles(editions: list[dict[str, Any]], now: datetime, lookback_days: int) -> list[str]:
    """Titles from the last ``lookback_days`` of the AI Daily archive.

    Purely for the briefing prompt's "avoid repeating" context — the
    mechanical dedupe against these same editions runs separately.
    """
    if lookback_days < 1:
        return []
    cutoff = now.date() - timedelta(days=lookback_days)
    titles: list[str] = []
    for edition in editions:
        if not isinstance(edition, dict):
            continue
        published = _parse_date(edition.get("date"))
        if published is None or not cutoff <= published <= now.date():
            continue
        entries = edition.get("stories")
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("title"), str):
                titles.append(entry["title"])
    return titles


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def _render_editions(editions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep archive links resolvable and show the change sentence only once."""
    coverage = {
        edition["date"]: {normalize_url(story.get("url", "")) for story in edition["stories"]}
        for edition in editions
    }
    views = []
    for edition in editions:
        stories = []
        for story in edition["stories"]:
            follow_up = story.get("follow_up")
            if follow_up is None:
                stories.append(story)
                continue
            view = {key: value for key, value in story.items() if key != "follow_up"}
            stories.append(view)
            if not isinstance(follow_up, dict):
                continue
            previous = follow_up.get("previous_date")
            change = follow_up.get("what_changed")
            facts = story.get("what_happened")
            if (
                not isinstance(previous, str)
                or not (url := normalize_url(story.get("url", "")))
                or url not in coverage.get(previous, set())
                or not (previous_date := _parse_date(previous))
                or previous != previous_date.isoformat()
                or previous >= edition["date"]
                or not isinstance(change, str)
                or not isinstance(facts, str)
            ):
                continue
            claims = split_sentences(facts)
            if change not in claims:
                continue
            background = " ".join(sentence for sentence in claims if sentence != change)
            view.update(follow_up=follow_up, what_happened=background, summary=background)
        views.append({**edition, "stories": stories})
    return views


def generate_ai_site(
    editions: list[dict[str, Any]],
    output_dir: Path,
    template_dir: Path | None = None,
    static_dir: Path | None = None,
    site_url: str = DEFAULT_SITE_URL,
    *,
    previous_output_dir: Path | None = None,
) -> list[Path]:
    """Generate AI Daily under the site's ai subdirectory."""
    if not editions:
        logging.warning("No AI Daily editions to render; skipping site generation.")
        return []

    output = output_dir / AI_DAILY_SUBDIR
    previous = (previous_output_dir or output_dir) / AI_DAILY_SUBDIR
    editions = _render_editions(sorted(editions, key=lambda e: e["date"], reverse=True))
    section_url = f"{site_url.rstrip('/')}/{AI_DAILY_SUBDIR}"
    written = render_edition_pages(
        editions,
        output,
        previous,
        template_dir or PACKAGE_DIR / "templates",
        template_name="ai_daily.html.jinja",
        date_field="date",
        section="AI Daily",
        site_url=section_url,
        metadata=_page_metadata,
    )

    shared_editions = [{**edition, "week": edition["date"]} for edition in editions]
    written.append(
        syndication.write_feed(
            shared_editions,
            output,
            section_url,
            title="LastWeekIn.Tech — AI Daily",
            subtitle="The 4-5 AI developments that mattered today.",
            entry_title=lambda date: f"AI Daily — {date}",
            entry_kind="ai-daily",
        )
    )
    written.append(syndication.write_sitemap(shared_editions, output, section_url))
    copy_assets(static_dir or PACKAGE_DIR / "static", output, previous, section=AI_DAILY_SUBDIR)
    logging.info(f"Generated {len(written)} AI Daily pages in {output}")
    return written


def _page_metadata(date: str, count: int, latest: bool) -> tuple[str, str]:
    title = "LastWeekIn.Tech — AI Daily"
    return (
        title if latest else f"{title}, {date}",
        f"The {count} AI developments that mattered on {date}, "
        "with analysis and what to watch next.",
    )
