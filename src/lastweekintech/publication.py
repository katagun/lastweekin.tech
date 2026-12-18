"""Stage a complete site render and keep the validated edition for retries."""

import json
import logging
import os
import stat
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Protocol

from filelock import FileLock

from lastweekintech.quality import has_feed_markup

ARCHIVE_DIRNAME = "archive"


def validate_reader_copy(edition: dict[str, Any]) -> None:
    """Check new copy before staging, including imported drafts and fallback text."""
    fields = ("title", "summary", "what_happened", "why", "why_it_matters", "watch_next")
    for row in [edition, *edition.get("stories", [])]:
        if not isinstance(row, dict):
            raise ValueError("Malformed edition content.")
        for key in ("intro", *fields):
            if isinstance(value := row.get(key), str) and has_feed_markup(value):
                raise ValueError(f"Feed navigation in {key}. Review the source before publication.")


class SiteRenderer(Protocol):
    def __call__(
        self, editions: list[dict[str, Any]], output_dir: Path, *, previous_output_dir: Path
    ) -> list[Path]: ...


def canonical_date(value: str) -> str:
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError("expected YYYY-MM-DD")
    return value


def write_json(path: Path, edition: dict[str, Any]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(edition, indent=2, ensure_ascii=False) + "\n").encode()
    with NamedTemporaryFile(
        mode="wb", dir=path.parent, suffix=".publish-tmp", delete=False
    ) as pending:
        temp = Path(pending.name)
        try:
            pending.write(payload)
            pending.flush()
            os.fsync(pending.fileno())
            pending.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return payload


def read_edition(path: Path, date_field: str, expected_date: str | None = None) -> dict[str, Any]:
    try:
        edition = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read the edition from {path}.") from exc
    return validate_edition(edition, path, date_field, expected_date)


def validate_edition(
    edition: object, path: Path, date_field: str, expected_date: str | None = None
) -> dict[str, Any]:
    if not isinstance(edition, dict) or not isinstance(edition.get(date_field), str):
        raise ValueError(f"Edition in {path} needs a {date_field} field.")
    label = canonical_date(edition[date_field])
    if expected_date is not None and label != expected_date:
        raise ValueError(f"Edition date {label} disagrees with the filename.")
    stories = edition.get("stories")
    if not isinstance(stories, list) or not all(_valid_story(story) for story in stories):
        raise ValueError(f"Edition in {path} has an invalid stories collection.")
    if not isinstance(edition.get("generated_at", ""), str):
        raise ValueError(f"Edition in {path} has an invalid generated_at value.")
    edition.setdefault("generated_at", f"{label}T00:00:00Z")
    return edition


def _valid_story(story: Any) -> bool:
    if not isinstance(story, dict) or not isinstance(story.get("title"), str):
        return False
    if type(story.get("source_count", 0)) is not int or type(story.get("rank", 0)) is not int:
        return False
    sources = story.get("sources", [])
    return isinstance(sources, list) and all(isinstance(source, str) for source in sources)


def list_archive(data_dir: Path, date_field: str) -> list[dict[str, Any]]:
    """Read valid archived editions newest first. Log and omit damaged entries."""
    editions = []
    for path in sorted((data_dir / ARCHIVE_DIRNAME).glob("*.json"), reverse=True):
        try:
            editions.append(read_edition(path, date_field, expected_date=path.stem))
        except ValueError as exc:
            logging.warning(f"Skipping invalid archive entry {path}: {exc}")
    return editions


def save_edition_json(
    edition: dict[str, Any], data_dir: Path, date_field: str
) -> tuple[Path, Path]:
    label = canonical_date(edition[date_field])
    archive_path = data_dir / ARCHIVE_DIRNAME / f"{label}.json"
    latest_path = data_dir / "latest.json"
    write_json(archive_path, edition)
    latest = max([edition, *list_archive(data_dir, date_field)], key=lambda item: item[date_field])
    write_json(latest_path, latest)
    return latest_path, archive_path


@dataclass(frozen=True)
class Publication:
    data_dir: Path
    site_dir: Path
    date_field: str
    edition_date: str
    site_section: str = ""

    @property
    def _state_dir(self) -> Path:
        return self.data_dir / ".publication"

    @property
    def lock(self) -> FileLock:
        return FileLock(self._state_dir / "publisher.lock")

    @property
    def archive_path(self) -> Path:
        return self.data_dir / ARCHIVE_DIRNAME / f"{self.edition_date}.json"

    @property
    def _pending_path(self) -> Path:
        return self._state_dir / f"{self.edition_date}.json"

    @property
    def _latest_path(self) -> Path:
        return self.data_dir / "latest.json"

    def complete(self) -> bool:
        if self._pending_path.exists() or not all(
            _has_file(p) for p in self._site_paths(self.site_dir)
        ):
            return False
        try:
            read_edition(self.archive_path, self.date_field, expected_date=self.edition_date)
            read_edition(self._latest_path, self.date_field)
        except ValueError:
            return False
        return True

    def recover(self, *, force: bool) -> dict[str, Any] | None:
        """Resume a pending render, including one interrupted during a forced rebuild."""
        path = self._pending_path
        if not path.exists():
            if force or not self.archive_path.exists():
                return None
            path = self.archive_path
        try:
            return read_edition(path, self.date_field, expected_date=self.edition_date)
        except ValueError:
            if force:
                return None
            raise

    def _site_paths(self, root: Path) -> list[Path]:
        site = root / self.site_section
        return [
            site / "index.html",
            site / "feed.xml",
            site / "sitemap.xml",
            site / "style.css",
            site / "archive.js",
            site / ARCHIVE_DIRNAME / "index.html",
            site / ARCHIVE_DIRNAME / f"{self.edition_date}.html",
        ]

    def publish(
        self,
        edition: dict[str, Any],
        archive: list[dict[str, Any]],
        render: SiteRenderer,
    ) -> None:
        """Call under the edition lock. Keep recovery state until all files are in place."""
        validate_reader_copy(edition)
        write_json(self._pending_path, edition)
        editions = [edition]
        for saved in archive:
            archived_date = saved.get(self.date_field)
            if not isinstance(archived_date, str):
                raise ValueError("Archived editions must use calendar dates in YYYY-MM-DD format.")
            if canonical_date(archived_date) != self.edition_date:
                editions.append(saved)
        latest = max(editions, key=lambda e: e[self.date_field])

        self.site_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".lwit-site-", dir=self.site_dir) as temp:
            stage = Path(temp)
            rendered = render(editions, stage, previous_output_dir=self.site_dir)
            if not all(_has_file(path) for path in [*rendered, *self._site_paths(stage)]):
                raise OSError("Staged site is missing one or more generated files.")

            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    target = self.site_dir / path.relative_to(stage)
                    if target.is_file() and target.samefile(path):
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(target)

        write_json(self._latest_path, latest)
        write_json(self.archive_path, edition)
        self._pending_path.unlink()


def _has_file(path: Path) -> bool:
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0
