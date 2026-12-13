"""
Main CLI application for the LastWeekIn.Tech pipeline.
"""

import json
import logging
import os
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, date, datetime, time
from functools import partial
from pathlib import Path
from typing import Annotated, Any

import typer

from lastweekintech import ai_daily, metrics, pipeline
from lastweekintech.briefer import Briefer
from lastweekintech.config import ConfigError, get_config
from lastweekintech.draft import read_draft, save_draft
from lastweekintech.editor import Editor
from lastweekintech.publication import Publication, canonical_date
from lastweekintech.summarizer import Summarizer
from lastweekintech.validation import DigestValidationError, assert_publishable

app = typer.Typer(add_completion=False)

DraftOutput = Annotated[
    Path | None, typer.Option("--draft-out", help="Save a validated draft for review and exit.")
]
PreparedDraftOutput = Annotated[
    Path | None, typer.Option("--prepare-draft", help="Prepare the next edition for a publisher.")
]


def _capture_draft(
    draft_out: Path | None,
    edition: dict[str, Any],
    record: metrics.RunMetrics,
    *,
    include_record: bool = False,
) -> bool:
    if draft_out is not None:
        record.status = "prepared"
        digest = save_draft(
            draft_out,
            record.product,
            edition,
            exceptions=record.validation_reasons,
            generation_record=metrics.attempt_payload(record) if include_record else None,
        )
        typer.echo(f"Saved validated draft {draft_out}\nSHA-256 {digest}")
        return True
    if not record.validation_reasons:
        if capture := os.getenv("LWIT_DRAFT_ARTIFACT"):
            path = Path(capture)
            digest = save_draft(path, record.product, edition)
            typer.echo(f"Saved validated draft {path}\nSHA-256 {digest}")
    return False


def _edition_date(value: str | None, now: datetime, option: str) -> str:
    try:
        label = canonical_date(value if value is not None else now.date().isoformat())
    except ValueError as exc:
        raise typer.BadParameter(
            "Expected a calendar date in YYYY-MM-DD format.", param_hint=option
        ) from exc
    if label > now.date().isoformat():
        raise typer.BadParameter("Edition dates cannot be in the future.", param_hint=option)
    return label


def _curation_time(publication: Publication, now: datetime) -> datetime:
    end_of_day = datetime.combine(
        date.fromisoformat(publication.edition_date), time.max, tzinfo=UTC
    )
    return min(now, end_of_day)


def _reuse_edition(
    publication: Publication,
    force: bool,
    config_path: Path | None,
    read_archive: Callable[[], list[dict[str, Any]]],
    render: Callable[..., list[Path]],
    record: metrics.RunMetrics,
    *,
    prepare_draft: Path | None = None,
) -> bool:
    if not force and publication.complete():
        record.status = "already_published"
        typer.secho(
            f"The {publication.edition_date} edition is already published "
            f"({publication.archive_path}); use --force to rebuild it.",
            fg=typer.colors.YELLOW,
        )
        return True
    try:
        edition = publication.recover(force=force)
        if edition is None:
            return False
        if prepare_draft is not None:
            return _capture_draft(prepare_draft, edition, record)
        config = get_config(config_path)
    except (ConfigError, ValueError) as exc:
        record.status = "configuration_error"
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    with record.stage("recover"):
        publication.publish(edition, read_archive(), partial(render, site_url=config.site_url))
    record.status = "recovered"
    typer.secho(f"Recovered publication for {publication.edition_date}.", fg=typer.colors.GREEN)
    return True


@app.command("run")
def run(
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", "-d", help="Where latest.json and the archive are written."),
    ] = Path("data"),
    site_dir: Annotated[
        Path,
        typer.Option("--site-dir", "-s", help="Where the static site is written."),
        # A directory of its own, not the repository root: the host serves this
        # tree verbatim, and the root holds source, tests and tooling that have
        # no business being fetchable from the public site.
    ] = Path("public"),
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to config.yaml."),
    ] = None,
    week: Annotated[
        str | None,
        typer.Option("--week", "-w", help="Edition date (YYYY-MM-DD). Defaults to today, UTC."),
    ] = None,
    skip_gate: Annotated[
        bool,
        typer.Option("--skip-gate", help="Allow story-count and missing-summary exceptions."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Rebuild and overwrite an already-published week."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the edition instead of writing any files."),
    ] = False,
    no_metrics: Annotated[
        bool,
        typer.Option("--no-metrics", help="Skip writing the run record to data/runs/."),
    ] = False,
    draft_out: DraftOutput = None,
    prepare_draft: PreparedDraftOutput = None,
):
    """Run the LastWeekIn.Tech data pipeline."""
    now = datetime.now(UTC)
    week = _edition_date(week, now, "--week")
    publication = Publication(data_dir, site_dir, "week", week)
    if draft_out is not None and (dry_run or skip_gate):
        raise typer.BadParameter("Use --draft-out by itself for a validated preview.")
    if prepare_draft is not None and (dry_run or draft_out is not None):
        raise typer.BadParameter("Use --prepare-draft without a preview option.")
    preview = dry_run or draft_out is not None
    with (
        nullcontext() if preview else publication.lock,
        metrics.track_run(
            week, data_dir, product="weekly", enabled=not (preview or no_metrics)
        ) as record,
    ):
        if not preview and _reuse_edition(
            publication,
            force,
            config_path,
            partial(pipeline.list_editions, data_dir),
            pipeline.generate_site,
            record,
            prepare_draft=prepare_draft,
        ):
            return
        _run_weekly(
            publication,
            config_path,
            now,
            skip_gate,
            dry_run,
            prepare_draft or draft_out,
            record,
            include_record=prepare_draft is not None and not no_metrics,
        )


def _run_weekly(
    publication: Publication,
    config_path: Path | None,
    now: datetime,
    skip_gate: bool,
    dry_run: bool,
    draft_out: Path | None,
    record: metrics.RunMetrics,
    *,
    include_record: bool,
) -> None:
    data_dir = publication.data_dir
    week = publication.edition_date
    try:
        config = get_config(config_path)
        summarizer = Summarizer(config.summarizer)
        editor = Editor(config.editor) if config.editor.enabled else None
    except (ConfigError, ValueError) as e:
        record.status = "configuration_error"
        typer.secho(f"Configuration error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from e

    archive = pipeline.list_editions(data_dir)
    digest = pipeline.build_digest(
        config,
        summarizer,
        now=_curation_time(publication, now),
        editor=editor,
        # Read before the run so a story still riding a week-old Hacker News
        # thread does not top two editions in a row.
        editions=[edition for edition in archive if edition["week"] < week],
        metrics=record,
    )
    stories = digest.stories

    # The gate runs before anything is written, so a bad week leaves last
    # week's edition live rather than replacing it with something broken. The
    # run record is kept either way: a refused week is exactly the week whose
    # numbers you want to read afterwards.
    try:
        with record.stage("validate"):
            assert_publishable(stories, config)
    except DigestValidationError as e:
        record.validation_reasons = e.reasons
        if not (skip_gate and e.can_publish_incomplete()):
            record.status = "rejected"
            typer.secho(str(e), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from e
        logging.warning(f"--skip-gate set; allowing completeness exceptions. {e}")

    edition = pipeline.build_edition(
        stories,
        week=week,
        now=now,
        intro=digest.intro,
        intro_evidence=digest.intro_evidence,
    )

    if dry_run:
        typer.echo(json.dumps(edition, indent=2, ensure_ascii=False))
        return

    if _capture_draft(draft_out, edition, record, include_record=include_record):
        return

    with record.stage("publish"):
        publication.publish(
            edition, archive, partial(pipeline.generate_site, site_url=config.site_url)
        )
    record.status = "published"
    typer.secho(f"Published the edition for {week}.", fg=typer.colors.GREEN)


@app.command("ai-daily")
def ai_daily_command(
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", "-d", help="Where the AI Daily data lives."),
    ] = Path("data"),
    site_dir: Annotated[
        Path,
        typer.Option("--site-dir", "-s", help="Where the static site is written."),
    ] = Path("public"),
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to config.yaml."),
    ] = None,
    date: Annotated[
        str | None,
        typer.Option("--date", help="Briefing date (YYYY-MM-DD). Defaults to today, UTC."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Rebuild and overwrite an already-published day."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the briefing instead of writing any files."),
    ] = False,
    draft_out: DraftOutput = None,
    prepare_draft: PreparedDraftOutput = None,
):
    """Run the AI Daily briefing pipeline."""
    now = datetime.now(UTC)
    date = _edition_date(date, now, "--date")
    publication = Publication(
        data_dir / ai_daily.AI_DAILY_SUBDIR,
        site_dir,
        "date",
        date,
        site_section=ai_daily.AI_DAILY_SUBDIR,
    )
    if draft_out is not None and dry_run:
        raise typer.BadParameter("Use --draft-out by itself for a validated preview.")
    if prepare_draft is not None and (dry_run or draft_out is not None):
        raise typer.BadParameter("Use --prepare-draft without a preview option.")
    preview = dry_run or draft_out is not None
    with (
        nullcontext() if preview else publication.lock,
        metrics.track_run(
            date, publication.data_dir, product="ai_daily", enabled=not preview
        ) as record,
    ):
        if not preview and _reuse_edition(
            publication,
            force,
            config_path,
            partial(ai_daily.list_ai_editions, data_dir),
            ai_daily.generate_ai_site,
            record,
            prepare_draft=prepare_draft,
        ):
            return
        _run_ai_daily(
            publication,
            data_dir,
            config_path,
            now,
            dry_run,
            prepare_draft or draft_out,
            record,
            include_record=prepare_draft is not None,
        )


def _run_ai_daily(
    publication: Publication,
    data_dir: Path,
    config_path: Path | None,
    now: datetime,
    dry_run: bool,
    draft_out: Path | None,
    record: metrics.RunMetrics,
    *,
    include_record: bool,
) -> None:
    try:
        config = get_config(config_path)
    except ConfigError as e:
        record.status = "configuration_error"
        typer.secho(f"Configuration error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from e

    if not config.ai_daily.enabled:
        record.status = "disabled"
        typer.secho("AI Daily is disabled in config.yaml.", fg=typer.colors.YELLOW)
        return

    try:
        briefer = Briefer(config.ai_daily.briefing)
    except ValueError as e:
        record.status = "configuration_error"
        typer.secho(f"Configuration error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from e

    date = publication.edition_date
    archive = ai_daily.list_ai_editions(data_dir)
    digest = ai_daily.build_ai_daily(
        config,
        briefer,
        now=_curation_time(publication, now),
        editions=[edition for edition in archive if edition["date"] < date],
        metrics=record,
    )

    with record.stage("validate"):
        problem = ai_daily.briefing_problem(digest.briefs, config.ai_daily)
    if problem:
        record.status = "rejected"
        record.validation_reasons = [problem]
        typer.secho(
            f"Refusing to publish the AI Daily briefing: {problem}.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    edition = ai_daily.build_ai_edition(
        digest.briefs,
        date=date,
        now=now,
        intro=digest.intro,
        excerpt_chars=config.ai_daily.briefing.excerpt_chars,
        intro_evidence=digest.intro_evidence,
    )

    if dry_run:
        typer.echo(json.dumps(edition, indent=2, ensure_ascii=False))
        return

    if _capture_draft(draft_out, edition, record, include_record=include_record):
        return

    with record.stage("publish"):
        publication.publish(
            edition, archive, partial(ai_daily.generate_ai_site, site_url=config.site_url)
        )
    record.status = "published"
    typer.secho(f"Published the AI Daily briefing for {date}.", fg=typer.colors.GREEN)


@app.command("publish-draft")
def publish_draft(
    path: Annotated[Path, typer.Argument(help="Validated edition draft to publish.")],
    sha256: Annotated[str, typer.Option("--sha256", help="SHA-256 of the approved file.")],
    data_dir: Annotated[Path, typer.Option("--data-dir", "-d")] = Path("data"),
    site_dir: Annotated[Path, typer.Option("--site-dir", "-s")] = Path("public"),
    config_path: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    force: Annotated[bool, typer.Option("--force", help="Replace an existing edition.")] = False,
    product: Annotated[
        str | None, typer.Option("--product", help="Expected draft product.")
    ] = None,
    edition_date: Annotated[
        str | None, typer.Option("--edition-date", help="Expected draft edition date.")
    ] = None,
    skip_gate: Annotated[
        bool, typer.Option("--skip-gate", help="Accept an approved weekly completeness override.")
    ] = False,
) -> None:
    """Publish an approved draft without fetching articles or calling models."""
    try:
        draft = read_draft(path, sha256, allow_incomplete=skip_gate)
        edition = draft.edition
        if product is not None and product != draft.product:
            raise ValueError("The approved draft is for a different product.")
        config = get_config(config_path)
        if draft.product == "weekly":
            date_field, section = "week", ""
            read_archive, render = pipeline.list_editions, pipeline.generate_site
        else:
            date_field, section = "date", ai_daily.AI_DAILY_SUBDIR
            read_archive, render = ai_daily.list_ai_editions, ai_daily.generate_ai_site

        label = _edition_date(edition[date_field], datetime.now(UTC), "draft date")
        if edition_date is not None and edition_date != label:
            raise ValueError("The approved draft is for a different edition date.")
        publication = Publication(data_dir / section, site_dir, date_field, label, section)
        with publication.lock:
            if publication.complete() and publication.recover(force=False) == edition:
                typer.echo(f"The approved {label} edition is already published.")
                return
            existing = publication.recover(force=force)
            if existing is not None and not force and existing != edition:
                raise ValueError(f"The {label} edition is different. Use --force to replace it.")
            publication.publish(
                edition, read_archive(data_dir), partial(render, site_url=config.site_url)
            )
            if draft.generation_record is not None:
                metrics.write_published_draft_metrics(draft.generation_record, publication.data_dir)
    except (ConfigError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"Published the approved {label} draft.")


if __name__ == "__main__":
    app()
