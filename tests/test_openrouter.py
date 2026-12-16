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
        title="Northstar acquires AI firm Meridian",
        content="Northstar acquired chip designer Meridian for 40 million dollars.",
    )
    return make_story(title=article.title, articles=[article])


def check_requests(create, expected):
    assert len(create.call_args_list) == len(expected)
    for call, (model, stage, effort) in zip(create.call_args_list, expected, strict=True):
        options = call.kwargs
        assert options["model"] == model
        assert "temperature" not in options
        assert options["extra_body"].get("reasoning", {}).get("effort") == effort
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
        "what_happened": ["C1S1"],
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
        response({
            "notes": [
                {
                    "id": "impact-1",
                    "text": "Northstar could bring chip design in house.",
                    "evidence_id": "C1S1",
                }
            ]
        }),
        response({"approved": ["impact-1"]}),
    ]
    metrics = RunMetrics()
    metrics.record_model_budget("briefer", briefer)
    result = briefer.brief([candidate], 1, 1, 0, [])
    assert result.picks[0].what_happened_evidence == (ref,)
    assert result.picks[0].reviewed_copy
    assert result.picks[0].why_it_matters_evidence == (ref,)
    check_requests(
        create,
        [
            (SONNET, "daily_selection", "medium"),
            (LUNA, "daily_review", "low"),
            (HAIKU, "daily_repair", "none"),
            (FLASH, "daily_repair", "minimal"),
            (HAIKU, "note_retry", "none"),
            (LUNA, "note_review", "low"),
        ],
    )
    attempts = metrics.to_dict()["model_attempts"]["briefer"]
    assert [a["cost"] for a in attempts] == [0.001, 0.001, 0.001, None, 0.001, 0.001]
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
        response({
            "picks": [{"n": 1, "headline": "", "why": None, "watch_next": None}],
            "intro": [],
        }),
        response({"picks": [], "intro": []}),
        response({"picks": [], "intro": []}),
    ]
    assert editor.select([candidate], 1, 0, 0)
    editor.repair(Digest([candidate]))
    for call in create.call_args_list:
        schema = call.kwargs["response_format"]["json_schema"]["schema"]
        fields = schema["properties"]["picks"]["items"]["required"]
        assert {"why", "watch_next"}.issubset(fields)
    check_requests(
        create,
        [
            (SONNET, "weekly_selection", "medium"),
            (HAIKU, "weekly_repair", "none"),
            (SONNET, "weekly_repair", "medium"),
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


def test_short_citations_preserve_followups_notes_and_literal_prose():
    from lastweekintech.openrouter import _restore_citations, _shorten_citations

    data = {
        "candidates": [
            {
                "n": 1,
                "source_sentences": [{"evidence_id": "update-abc", "text": "S2 is literal."}],
                "follow_up": {"update_evidence_id": "update-abc"},
            },
            {"n": 2, "source_sentences": [{"evidence_id": "1-def", "text": "Another source."}]},
        ]
    }
    messages = [{"role": "user", "content": json.dumps(data)}]
    sent, references = _shorten_citations(messages)
    assert json.loads(messages[0]["content"]) == data
    first, second = json.loads(sent[0]["content"])["candidates"]
    assert first["follow_up"]["update_evidence_id"] == "C1S1"
    assert first["source_sentences"] == [{"evidence_id": "C1S1", "text": "S2 is literal."}]
    assert second["source_sentences"][0]["evidence_id"] == "C2S1"

    answer = {
        "intro": ["C1S1"],
        "picks": [
            {
                "what_happened": ["C2S1", "S99"],
                "summary": ["S2 is literal."],
                "watch_next": {"evidence_id": "C1S1", "text": "Watch S1."},
            }
        ],
    }
    restored = json.loads(_restore_citations(json.dumps(answer), references))
    assert restored["intro"] == ["update-abc"]
    [pick] = restored["picks"]
    assert pick["what_happened"] == ["1-def", ""]
    assert pick["summary"] == ["S2 is literal."]
    assert pick["watch_next"] == {"evidence_id": "update-abc", "text": "Watch S1."}
    assert not _restore_citations('{"picks":', references)


def test_repair_references_are_scoped_to_the_current_request():
    from lastweekintech.openrouter import _shorten_citations

    data = {"stories": [{"n": 1, "source_sentences": {"1-aaa": "One.", "2-bbb": "Two."}}]}
    sent, references = _shorten_citations([{"role": "user", "content": json.dumps(data)}])
    assert references == {"C1S1": "1-aaa", "C1S2": "2-bbb"}
    assert json.loads(sent[0]["content"])["stories"][0]["source_sentences"] == {
        "C1S1": "One.",
        "C1S2": "Two.",
    }
