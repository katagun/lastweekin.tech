"""Transport an edition that has already passed its product's publish gate."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from lastweekintech.publication import validate_edition, write_json


def save_draft(path: Path, product: str, edition: dict[str, Any]) -> str:
    payload = write_json(
        path,
        {
            "version": 1,
            "product": product,
            "validation": "passed",
            "edition": edition,
        },
    )
    return sha256(payload).hexdigest()


def read_draft(path: Path, digest: str) -> tuple[str, dict[str, Any]]:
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
        or draft.get("validation") != "passed"
        or draft.get("product") not in ("weekly", "ai_daily")
    ):
        raise ValueError("Expected a validated Weekly or AI Daily draft.")
    product: str = draft["product"]
    date_field = "week" if product == "weekly" else "date"
    raw_edition = draft.get("edition")
    if not isinstance(raw_edition, dict) or not raw_edition.get("generated_at"):
        raise ValueError("The draft is missing its generation timestamp.")
    edition = validate_edition(raw_edition, path, date_field)
    return product, edition
