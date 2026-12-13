"""Exercise the real editorial transport with offline provider responses."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from conftest import make_article, make_story

from lastweekintech.briefer import Briefer, brief_citations
from lastweekintech.config import get_config
from lastweekintech.domain import Digest
from lastweekintech.editor import Editor
from lastweekintech.metrics import RunMetrics
from lastweekintech.openrouter import OPENROUTER_BASE_URL
from lastweekintech.summarizer import Summarizer

SONNET = "anthropic/claude-sonnet-5.5"
HAIKU = "anthropic/claude-haiku-5.5"
LUNA = "openai/gpt-5.6-luna"
FLASH = "google/gemini-3.7-flash"


def response(body, cost=0.001):
    usage = SimpleNamespace(
        prompt_tokens=120,
        completion_tokens=78,
        cost=cost,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=14),
    )
    message = SimpleNamespace(content=json.dumps(body))
    return SimpleNamespace(
        usage=usage, choices=[SimpleNamespace(message=message, finish_reason="stop")]
    )


@pytest.fixture
def candidate():
    article = make_article(
        title="Northstar acquires Meridian",
        content="Northstar acquired chip designer Meridian for 40 million dollars.",
    )
    return make_story(title=article.title, articles=[article])


def check_requests(create, expected):
    assert len(create.call_args_list) == len(expected)
    for call, (model, stage, effort) in zip(create.call_args_list, expected, strict=True):
        options = call.kwargs
        assert options["model"] == model
        assert "temperature" not in options
        assert options["extra_body"]["reasoning"]["effort"] == effort
        fmt = options["response_format"]
        assert fmt["type"] == "json_schema"
        assert fmt["json_schema"]["name"] == stage
        assert fmt["json_schema"]["strict"] is True
        schema = fmt["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_daily_routes_review_and_repair_and_keeps_rejected_costs(candidate):
    [ref] = brief_citations(candidate.title, candidate.articles[0], 600)
    pick = {
        "n": 1,
        "theme": "Companies",
        "what_happened": ["S1"],
        "headline": "Northstar buys chip designer Meridian",
        "summary": ["Northstar paid 40 million dollars to acquire chip designer Meridian."],
        "why_it_matters": None,
        "watch_next": None,
    }
    briefer = Briefer(get_config().ai_daily.briefing, complete=Mock())
    briefer._client = Mock()
    briefer._complete = briefer._complete_via_api
    create = briefer._client.chat.completions.create
    create.side_effect = [
        response({"picks": [pick], "intro": [], "reserves": []}),
        response({"approved": [1], "reject_impact": [], "reject_watch": []}),
        response({"picks": [], "intro": []}),
        response({"picks": [], "intro": []}, cost=None),
    ]
    metrics = RunMetrics()
    metrics.record_model_budget("briefer", briefer)
    result = briefer.brief([candidate], 1, 1, 0, [])
    assert result.picks[0].what_happened_evidence == (ref,)
    assert result.picks[0].reviewed_copy
    check_requests(
        create,
        [
            (SONNET, "daily_selection", "medium"),
            (LUNA, "daily_review", "low"),
            (HAIKU, "daily_repair", "none"),
            (FLASH, "daily_repair", "minimal"),
        ],
    )
    attempts = metrics.to_dict()["model_attempts"]["briefer"]
    assert [a["cost"] for a in attempts] == [0.001, 0.001, 0.001, None]
    assert attempts[2]["outcome"] == "rejected"
    assert attempts[2]["stage"] == "daily_repair"
    assert attempts[0]["prompt_tokens"] == 120
    assert attempts[0]["completion_tokens"] == 78
    assert attempts[0]["reasoning_tokens"] == 14
    assert "Northstar" not in json.dumps(attempts)


def test_weekly_editor_and_repair(candidate):
    editor = Editor(get_config().editor, complete=Mock())
    editor._client = Mock()
    editor._complete = editor._complete_via_api
    create = editor._client.chat.completions.create
    create.side_effect = [
        response({"picks": [{"n": 1, "why": []}], "intro": []}),
        response({"picks": [], "intro": []}),
        response({"picks": [], "intro": []}),
    ]
    assert editor.select([candidate], 1, 0, 0)
    editor.repair(Digest([candidate]))
    check_requests(
        create,
        [
            (SONNET, "weekly_selection", "medium"),
            (HAIKU, "weekly_repair", "none"),
            (FLASH, "weekly_repair", "minimal"),
        ],
    )


@pytest.mark.parametrize("cost, recorded", [(0, 0), (-1, None), (float("nan"), None), ("?", None)])
def test_weekly_summary_remains_plain_text(cost, recorded):
    summarizer = Summarizer(get_config().summarizer, complete=Mock())
    client = Mock()
    summarizer._clients = {OPENROUTER_BASE_URL: client}
    summarizer._complete = summarizer._complete_via_api
    create = client.chat.completions.create
    create.return_value = response("summary", cost)
    assert summarizer.summarize("article")
    assert create.call_args.kwargs["model"] == HAIKU
    assert "response_format" not in create.call_args.kwargs
    assert create.call_args.kwargs["extra_body"]["reasoning"]["effort"] == "none"
    [attempt] = summarizer.budget.attempts
    assert attempt.stage == "weekly_summary"
    assert attempt.cost == recorded
