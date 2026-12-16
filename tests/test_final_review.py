"""The last model may veto a draft but cannot write or reattach any prose."""

import json
from unittest.mock import Mock

import pytest
from conftest import make_article, make_story

from lastweekintech import pipeline
from lastweekintech.briefer import Briefer, brief_citations
from lastweekintech.config import get_config
from lastweekintech.domain import Digest, SummaryEvidence
from lastweekintech.editor import Editor
from lastweekintech.model_budget import ModelBudget
from lastweekintech.openrouter import Completion
from lastweekintech.review import Field, approved_fields

FACT = "The company lowered the wholesale cost of its AI processors."
CONTEXT = "The new price applies to shipments starting in June."
WHY = "The company could attract buyers for its AI processors."
WATCH = "Will retailers pass on the lower wholesale cost?"


@pytest.fixture
def story():
    article = make_article(title="Company cuts processor costs", content=f"{FACT} {CONTEXT}")
    return make_story(title=article.title, articles=[article])


@pytest.mark.parametrize(
    "reply",
    [
        Completion("broken"),
        Completion('{"approved":[true]}'),
        Completion('{"approved":["intro","unknown"]}'),
        Completion('{"approved":["intro","intro"]}'),
        Completion('{"approved":["intro"],"text":"Override"}'),
        Completion('{"approved":["intro"]}', finish_reason="length"),
        TimeoutError(),
    ],
)
def test_invalid_decisions_cannot_authorize_prose(reply):
    budget = ModelBudget(5, 10)
    complete = Mock(side_effect=[reply])
    assert not approved_fields(
        [Field("intro", "News", ["Source"])],
        "reviewer",
        "weekly_final_review",
        budget,
        complete,
        1000,
    )
    assert budget.attempts[0].fields_approved is None


def test_draftless_daily_notes_pass_through_repair_then_final_veto(story):
    fact, context = brief_citations(story.title, story.articles[0], 600)
    pick = {
        "n": 1,
        "theme": "Companies",
        "what_happened": [fact],
        "watch_next": {"text": WATCH, "evidence_id": fact},
    }
    repair = {"n": 1, "why_it_matters": {"text": WHY, "evidence_id": fact}}
    answers = [
        {"picks": [pick]},
        {"intro": [context], "picks": [repair]},
        {"approved": ["watch-1"]},
    ]
    complete = Mock(side_effect=[Completion(json.dumps(a)) for a in answers])
    briefer = Briefer(get_config().ai_daily.briefing, complete=complete)
    verdict = briefer.brief([story], 1, 1, 0, [])
    assert [a.stage for a in briefer.budget.attempts] == [
        "daily_selection",
        "daily_repair",
        "daily_final_review",
    ]
    model, messages, _ = complete.call_args.args
    assert model == "openai/gpt-5.6-luna"
    fields = {row["id"]: row for row in json.loads(messages[-1]["content"])["fields"]}
    assert fields["impact-1"]["text"] == WHY
    assert fields["watch-1"]["evidence"] == [FACT]
    assert fields["intro"]["evidence"] == [CONTEXT]
    assert not verdict.intro and not verdict.intro_evidence
    [p] = verdict.picks
    assert p.account == FACT and p.watch_next == WATCH
    assert not p.why_it_matters and not p.why_it_matters_evidence
    assert briefer.budget.attempts[-1].fields_approved == 1


@pytest.mark.parametrize("approve_summary", [True, False])
def test_weekly_review_uses_actual_summary_source_and_clears_rejected_notes(story, approve_summary):
    fact, context = brief_citations(story.title, story.articles[0], 600)
    story.summary = FACT
    alternate = make_article(title=story.title, url="https://example.org/alt", content=FACT)
    story.articles.append(alternate)
    story.summary_evidence = SummaryEvidence(alternate.url, FACT, "summary-model")
    digest = Digest([story])
    repair = {
        "intro": [context],
        "picks": [
            {
                "n": 1,
                "why": {"text": WHY, "evidence_id": fact},
                "watch_next": {"text": WATCH, "evidence_id": fact},
            }
        ],
    }
    final = {"approved": ["summary-1"] if approve_summary else ["impact-1", "watch-1"]}
    complete = Mock(side_effect=[Completion(json.dumps(a)) for a in [repair, final]])
    editor = Editor(get_config().editor, complete=complete)
    editor.repair(digest)
    assert story.why == WHY and digest.intro == CONTEXT
    editor.budget.deadline = 0
    editor.review(digest)
    fields = json.loads(complete.call_args.args[1][-1]["content"])["fields"]
    assert {row["id"]: row["evidence"] for row in fields} == {
        "summary-1": [FACT],
        "impact-1": [FACT],
        "watch-1": [FACT],
        "intro": [CONTEXT],
    }
    assert bool(story.summary) == bool(story.summary_evidence) == approve_summary
    assert not story.why and not story.why_evidence
    assert not story.watch_next and not story.watch_next_evidence
    assert not digest.intro and not digest.intro_evidence
    assert [a.stage for a in editor.budget.attempts] == ["weekly_repair", "weekly_final_review"]


@pytest.mark.parametrize("approved", [["headline-1", "summary-1"], ["summary-1"], ["headline-1"]])
def test_weekly_headline_needs_approval_for_both_title_and_summary(story, approved):
    headline = "Company lowers wholesale cost of processors starting in June"
    story.summary = f"{FACT} {CONTEXT}"
    story.summary_evidence = SummaryEvidence(story.articles[0].url, story.summary, "model")
    complete = Mock(return_value=Completion(json.dumps({"approved": approved})))
    editor = Editor(get_config().editor, complete=complete)
    editor.review(Digest([story]), {id(story): headline})
    fields = json.loads(complete.call_args.args[1][-1]["content"])["fields"]
    assert {row["id"]: row["evidence"] for row in fields}["headline-1"] == [f"{FACT} {CONTEXT}"]
    [published] = pipeline.build_edition([story], "2026-08-10")["stories"]
    if len(approved) == 2:
        assert published["title"] == headline
        assert published["source_title"] == story.title
    else:
        assert published["title"] == story.title
        assert "source_title" not in published


def test_weekly_repairs_only_the_missing_watch_and_reviews_it_independently(story):
    fact, context = brief_citations(story.title, story.articles[0], 600)
    story.summary = FACT
    story.summary_evidence = SummaryEvidence(story.articles[0].url, FACT, "summary-model")
    digest = Digest([story])
    responses = [
        {
            "intro": [context],
            "picks": [
                {
                    "n": 1,
                    "why": {"text": WHY, "evidence_id": fact},
                    "watch_next": {"text": WATCH, "evidence_id": "wrong"},
                }
            ],
        },
        {
            "picks": [
                {
                    "n": 1,
                    "why": {"text": "This could increase processor costs.", "evidence_id": fact},
                    "watch_next": {"text": WATCH, "evidence_id": fact},
                }
            ]
        },
        {"approved": ["summary-1", "watch-1"]},
    ]
    complete = Mock(side_effect=[Completion(json.dumps(a)) for a in responses])
    editor = Editor(get_config().editor, complete=complete)
    editor.repair(digest)
    [row] = json.loads(complete.call_args.args[1][-1]["content"])["stories"]
    assert row["needs_watch_next"] and not row["needs_why"] and row["why"] == WHY
    assert story.why == WHY and story.watch_next == WATCH
    editor.review(digest)
    assert story.watch_next == WATCH and not story.why
    assert story.watch_next_evidence[0].evidence_id == fact
