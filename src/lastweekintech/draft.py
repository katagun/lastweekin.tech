"""Transport an edition that has already passed its product's publish gate."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from lastweekintech.publication import validate_edition, validate_reader_copy, write_json
from lastweekintech.validation import COMPLETENESS_CHECKS


@dataclass(frozen=True)
class EditionDraft:
    product: str
    edition: dict[str, Any]
    generation_record: dict[str, Any] | None


def _valid_override(product: str, reasons: object) -> bool:
    return (
        product == "weekly"
        and isinstance(reasons, list)
        and bool(reasons)
        and all(isinstance(reason, str) and reason in COMPLETENESS_CHECKS for reason in reasons)
    )


def save_draft(
    path: Path,
    product: str,
    edition: dict[str, Any],
    *,
    exceptions: list[str] | None = None,
    generation_record: dict[str, Any] | None = None,
) -> str:
    validate_reader_copy(edition)
    envelope = {"version": 1, "product": product, "validation": "passed", "edition": edition}
    if exceptions:
        if not _valid_override(product, exceptions):
            raise ValueError("Only weekly completeness exceptions can accompany a draft.")
        envelope["validation"] = "completeness_override"
        envelope["validation_exceptions"] = exceptions
    if generation_record is not None:
        envelope["generation_record"] = generation_record
    payload = write_json(path, envelope)
    return sha256(payload).hexdigest()


def read_draft(path: Path, digest: str, *, allow_incomplete: bool = False) -> EditionDraft:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read the draft from {path}.") from exc
    if sha256(payload).hexdigest() != digest.strip().lower():
        raise ValueError("The draft SHA-256 does not match the approved digest.")
    try:
        draft = json.loads(payload)
    except ValueError as exc:
        raise ValueError("The approved draft is not valid JSON.") from exc
    if (
        not isinstance(draft, dict)
        or type(draft.get("version")) is not int
        or draft["version"] != 1
        or draft.get("product") not in ("weekly", "ai_daily")
    ):
        raise ValueError("Expected a validated Weekly or AI Daily draft.")
    product: str = draft["product"]
    exceptions = draft.get("validation_exceptions", [])
    validation = draft.get("validation")
    if validation == "completeness_override" and _valid_override(product, exceptions):
        if not allow_incomplete:
            raise ValueError(
                "This weekly draft requires --skip-gate for its completeness exceptions."
            )
    elif validation != "passed" or exceptions != []:
        raise ValueError("The draft has an invalid validation result.")

    date_field = "week" if product == "weekly" else "date"
    raw_edition = draft.get("edition")
    if not isinstance(raw_edition, dict) or not raw_edition.get("generated_at"):
        raise ValueError("The draft is missing its generation timestamp.")
    edition = validate_edition(raw_edition, path, date_field)
    validate_reader_copy(edition)
    record = draft.get("generation_record")
    if record is not None and (
        not isinstance(record, dict)
        or record.get("product") != product
        or record.get("week") != edition[date_field]
        or record.get("status") != "prepared"
    ):
        raise ValueError("The draft's generation record does not match the edition.")
    return EditionDraft(product, edition, record)
