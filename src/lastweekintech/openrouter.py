"""OpenAI-compatible transport, with stage-specific OpenRouter controls."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from lastweekintech.model_budget import ModelBudget

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class Completion:
    """A model response, why generation stopped, and what it cost."""

    text: str
    finish_reason: str | None = None
    # Reasoning models spend part of the token budget thinking, and that
    # spend is invisible in the text. Carrying it out of the call is what
    # makes "how close was this to the ceiling?" an answerable question.
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None


CompleteFn = Callable[[str, list[dict[str, str]], int], Completion]


THEMES = (
    "Capabilities",
    "Companies",
    "Open Source",
    "Policy & Regulation",
    "Security & Safety",
    "Infrastructure & Chips",
    "Industry & Economics",
)

Schema = dict[str, Any]


def _object(**fields: Schema) -> Schema:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def _array(items: Schema) -> Schema:
    return {"type": "array", "items": items}


_STRING = {"type": "string"}
_INTEGER = {"type": "integer"}
_NOTE = _object(text=_STRING, evidence_id=_STRING)
_OPTIONAL_NOTE = {"anyOf": [_NOTE, {"type": "null"}]}
_DAILY_PICK = _object(
    n=_INTEGER,
    theme={"type": "string", "enum": list(THEMES)},
    what_happened=_array(_STRING),
    headline=_STRING,
    summary=_array(_STRING),
    why_it_matters=_OPTIONAL_NOTE,
    watch_next=_OPTIONAL_NOTE,
)
_SCHEMAS = {
    "weekly_selection": _object(
        intro=_array(_NOTE), picks=_array(_object(n=_INTEGER, why=_array(_NOTE)))
    ),
    "weekly_repair": _object(intro=_array(_STRING), picks=_array(_object(n=_INTEGER, why=_NOTE))),
    "daily_selection": _object(
        intro=_array(_STRING), picks=_array(_DAILY_PICK), reserves=_array(_DAILY_PICK)
    ),
    "daily_review": _object(
        approved=_array(_INTEGER), reject_impact=_array(_INTEGER), reject_watch=_array(_INTEGER)
    ),
    "daily_repair": _object(
        intro=_array(_STRING),
        picks=_array(_object(n=_INTEGER, why_it_matters=_OPTIONAL_NOTE, watch_next=_OPTIONAL_NOTE)),
    ),
}
_EFFORT = {
    "anthropic/claude-sonnet-5.5": "medium",
    "anthropic/claude-haiku-5.5": "none",
    "openai/gpt-5.6-luna": "low",
    "google/gemini-3.7-flash": "minimal",
}


def _options(stage: str, model: str, temperature: float) -> dict[str, Any]:
    options: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    if model in _EFFORT:
        extra["reasoning"] = {"effort": _EFFORT[model]}
    elif model != "anthropic/claude-sonnet-5":
        options["temperature"] = temperature
    if stage in _SCHEMAS:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": stage, "strict": True, "schema": _SCHEMAS[stage]},
        }
        extra["provider"] = {"require_parameters": True}
    if extra:
        options["extra_body"] = extra
    return options


def complete_chat(
    client: OpenAI,
    budget: ModelBudget,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> Completion:
    """Record usage before parsing, including paid responses rejected by local checks."""
    attempt = budget.active
    options = (
        _options(attempt.stage, model, temperature)
        if attempt and attempt.provider == OPENROUTER_BASE_URL
        else {"temperature": temperature}
    )
    response: Any = budget.request(
        lambda timeout: client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            timeout=timeout,
            **options,
        )
    )
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    reasoning_tokens = getattr(details, "reasoning_tokens", None)
    if attempt:
        attempt.prompt_tokens = getattr(usage, "prompt_tokens", None)
        attempt.completion_tokens = completion_tokens
        attempt.reasoning_tokens = reasoning_tokens
        cost = getattr(usage, "cost", None)
        if (
            isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and math.isfinite(cost)
            and cost >= 0
        ):
            attempt.cost = cost
    choice = response.choices[0]
    return Completion(
        text=choice.message.content or "",
        finish_reason=choice.finish_reason,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
    )
