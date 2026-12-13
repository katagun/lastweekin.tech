"""A machine-readable record of what one run actually did.

The pipeline degrades gracefully at every stage, which is the right behaviour
for an unattended batch job but leaves a successful run and a barely-successful
run looking identical from the outside. This module is how a run says what it
saw: how many articles arrived, how much of the week the candidate pool
covered, how many bodies failed to download, whether the AI floor was met
naturally or by promotion, and where the wall clock went.

Nothing here may cost an edition. The record is filled in as a side effect of a
run that would have happened anyway, and :func:`write_run_metrics` swallows
every error it can raise — a full disk must not turn a good digest into a
failed job.
"""

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from lastweekintech.model_budget import ModelAttempt, ModelBudget
from lastweekintech.publication import write_json

RUNS_DIRNAME = "runs"


@dataclass
class RunMetrics:
    """What one pipeline run observed.

    Passed into ``build_digest`` by the caller and filled in as the stages run,
    rather than accumulated in a module-level singleton: two runs in one process
    (the test suite does exactly this) must not see each other's numbers.
    """

    week: str = ""
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    attempt_id: str = field(default_factory=lambda: uuid4().hex)
    product: str = "weekly"
    status: str = "failed"
    error_type: str = ""
    validation_reasons: list[str] = field(default_factory=list)
    model_attempts: dict[str, list[ModelAttempt]] = field(default_factory=dict)

    # Intake.
    articles_from_feeds: int = 0
    articles_from_hn: int = 0
    articles_before_dedupe: int = 0
    articles_after_dedupe: int = 0
    source_verification_rejected: dict[str, int] = field(default_factory=dict)
    source_publishers: dict[str, int] = field(default_factory=dict)
    source_review: list[dict[str, str]] = field(default_factory=list)
    archived_source_matches: list[dict[str, str]] = field(default_factory=list)

    # Clustering. ``multi_source_stories`` is the one to watch: breadth of
    # coverage is weighted heavily in the ranking but fires rarely, so a run
    # where it is zero ranked entirely on Hacker News traction and recency.
    stories: int = 0
    multi_source_stories: int = 0
    max_sources: int = 0

    # Cross-week deduplication.
    repeats_dropped: int = 0
    repeats_restored: int = 0

    # The Perplexity consensus check. ``consensus_missed`` lists headlines the
    # wider press led with that the funnel never saw at all — a headline that
    # recurs here is how a missing feed announces itself.
    consensus_stories: int = 0
    consensus_matched: int = 0
    consensus_missed: list[str] = field(default_factory=list)

    # Candidate pool: only these stories have their bodies downloaded.
    candidate_stories: int = 0
    candidate_articles: int = 0
    extraction_succeeded: int = 0
    extraction_failed: int = 0

    categories: dict[str, int] = field(default_factory=dict)

    # The AI floor. ``ai_before_promotion`` is what the ranking produced on its
    # own; anything in ``ai_promoted`` is the floor overriding the ranking, and
    # a week where that number is large is a week the ranking disagreed with.
    ai_before_promotion: int = 0
    ai_promoted: int = 0
    ai_published: int = 0
    selection_adjustments: list[str] = field(default_factory=list)

    # Editorial selection. ``editor_overridden`` counts final stories the
    # guards substituted for the editor's own picks — a persistently high
    # number means the editor and the constraints disagree about the pool.
    editor_used: bool = False
    editor_model: str = ""
    editor_overridden: int = 0
    # The editor's token spend against its ceiling. ``editor_max_tokens`` is
    # recorded alongside the spend because 7100 tokens means nothing until you
    # know whether the budget was 8000 or 80000.
    editor_completion_tokens: int | None = None
    editor_reasoning_tokens: int | None = None
    editor_max_tokens: int = 0

    summaries: int = 0
    summaries_failed: int = 0
    summary_models: dict[str, str] = field(default_factory=dict)

    stage_seconds: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a stage, recording it even when the stage raises."""
        started = perf_counter()
        try:
            yield
        finally:
            self.stage_seconds[name] = round(perf_counter() - started, 3)

    def record_extraction(self, articles: list[Any]) -> None:
        """Count how many candidate bodies actually came back."""
        self.candidate_articles = len(articles)
        self.extraction_succeeded = sum(1 for a in articles if a.content)
        self.extraction_failed = len(articles) - self.extraction_succeeded

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def record_model_budget(self, stage: str, client: Any) -> None:
        budget = getattr(client, "budget", None)
        if isinstance(budget, ModelBudget):
            self.model_attempts[stage] = budget.attempts


def summarizer_model(summarizer: Any) -> str:
    """Best available answer to "which model wrote this summary?".

    ``Summarizer`` falls back down a list of models per call and does not report
    which one answered, so ``last_model`` is read first for any implementation
    that does, and the configured primary is the honest fallback: on a clean run
    it is correct, and on a run where the primary was rate-limited it names the
    model we *tried* rather than inventing one.
    """
    for attribute in ("last_model", "primary_model", "model_name"):
        value = getattr(summarizer, attribute, None)
        if isinstance(value, str) and value:
            return value
    return "unknown"


def write_run_metrics(metrics: RunMetrics, data_dir: Path) -> Path | None:
    """Write the run record to ``data/runs/<week>.json``.

    Returns the path written, or ``None`` if anything went wrong. Measurement
    is never allowed to fail a run, so every error is logged and swallowed.
    """
    return _write_run_metrics(metrics.to_dict, data_dir)


def write_published_draft_metrics(record: dict[str, Any], data_dir: Path) -> None:
    _write_run_metrics(lambda: record | {"status": "published"}, data_dir)


def _write_run_metrics(payload: Callable[[], dict[str, Any]], data_dir: Path) -> Path | None:
    try:
        record = payload()
        runs_dir = data_dir / RUNS_DIRNAME
        path = runs_dir / f"{record['week'] or 'unknown'}.json"
        write_json(path, record)
        logging.info(f"Wrote run metrics to {path}")
        return path
    except Exception as e:  # noqa: BLE001 - metrics must never cost an edition
        logging.warning(f"Could not write run metrics: {e}")
        return None


def attempt_payload(record: RunMetrics) -> dict[str, Any] | None:
    try:
        payload = record.to_dict()
        for field_name in ("consensus_missed", "summary_models"):
            payload.pop(field_name, None)
        return payload
    except Exception as exc:  # noqa: BLE001 - metrics must never cost an edition
        logging.warning(f"Could not collect attempt metrics: {type(exc).__name__}")
        return None


@contextmanager
def track_run(week: str, data_dir: Path, *, product: str, enabled: bool) -> Iterator[RunMetrics]:
    record = RunMetrics(week=week, product=product)
    try:
        yield record
    except BaseException as exc:
        if record.status not in {"rejected", "configuration_error"}:
            record.status = "failed"
        record.error_type = type(exc).__name__
        raise
    finally:
        if enabled:
            _save_attempt(record, data_dir)


def _save_attempt(record: RunMetrics, data_dir: Path) -> None:
    date_record = data_dir / RUNS_DIRNAME / f"{record.week}.json"
    failed = record.status in {"rejected", "failed", "configuration_error"}
    if record.status == "published" or (failed and not date_record.exists()):
        write_run_metrics(record, data_dir)
    try:
        path = data_dir / ".publication" / "attempts" / f"{record.attempt_id}.json"
        payload = attempt_payload(record)
        if payload is None:
            return
        write_json(path, payload)
        if artifact_path := os.getenv("LWIT_ATTEMPT_RECORD"):
            write_json(Path(artifact_path), payload)
    except Exception as exc:  # noqa: BLE001 - metrics must never cost an edition
        logging.warning(f"Could not write attempt record: {type(exc).__name__}")
