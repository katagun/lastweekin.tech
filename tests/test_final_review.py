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
from lastweekintech.quality import stock_note, usable_headline
from lastweekintech.review import Field, NoteContext, approved_fields, retry_notes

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
        {"notes": []},
    ]
    complete = Mock(side_effect=[Completion(json.dumps(a)) for a in answers])
    briefer = Briefer(get_config().ai_daily.briefing, complete=complete)
    verdict = briefer.brief([story], 1, 1, 0, [])
    assert [a.stage for a in briefer.budget.attempts] == [
        "daily_selection",
        "daily_repair",
        "daily_final_review",
        "note_retry",
    ]
    model, messages, _ = complete.call_args_list[2].args
    assert model == "openai/gpt-5.6-luna"
    fields = {row["id"]: row for row in json.loads(messages[-1]["content"])["fields"]}
    assert fields["impact-1"]["text"] == WHY
    assert fields["watch-1"]["evidence"] == [FACT]
    assert fields["intro"]["evidence"] == [CONTEXT]
    assert not verdict.intro and not verdict.intro_evidence
    [p] = verdict.picks
    assert p.account == FACT and p.watch_next == WATCH
    assert not p.why_it_matters and not p.why_it_matters_evidence
    assert briefer.budget.attempts[2].fields_approved == 1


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
    complete = Mock(side_effect=[Completion(json.dumps(a)) for a in [repair, final, {"notes": []}]])
    editor = Editor(get_config().editor, complete=complete)
    editor.repair(digest)
    assert story.why == WHY and digest.intro == CONTEXT
    editor.budget.deadline = 0
    editor.review(digest)
    fields = json.loads(complete.call_args_list[1].args[1][-1]["content"])["fields"]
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
    assert [a.stage for a in editor.budget.attempts] == ["weekly_repair", "weekly_final_review"] + (
        ["note_retry"] if approve_summary else []
    )


@pytest.mark.parametrize("approved", [["headline-1", "summary-1"], ["summary-1"], ["headline-1"]])
def test_weekly_headline_needs_approval_for_both_title_and_summary(story, approved):
    headline = "Company lowers wholesale cost of processors starting in June"
    story.summary = f"{FACT} {CONTEXT}"
    story.summary_evidence = SummaryEvidence(story.articles[0].url, story.summary, "model")
    complete = Mock(return_value=Completion(json.dumps({"approved": approved})))
    editor = Editor(get_config().editor, complete=complete)
    editor.review(Digest([story]), {id(story): headline})
    fields = json.loads(complete.call_args_list[0].args[1][-1]["content"])["fields"]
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
        {"notes": []},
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


NEW_IMPACT = "The company may win processor orders from smaller buyers."


def test_weekly_retries_only_vetoed_note_and_preserves_approved_evidence(story):
    fact, context = brief_citations(story.title, story.articles[0], 600)
    story.summary = FACT
    url = story.articles[0].url
    story.summary_evidence = SummaryEvidence(url, FACT, "model")
    answers = [
        {
            "picks": [
                {
                    "n": 1,
                    "why": {"text": WHY, "evidence_id": fact},
                    "watch_next": {"text": WATCH, "evidence_id": fact},
                }
            ],
            "intro": [context],
        },
        {"approved": ["summary-1", "watch-1"]},
        {"notes": [{"id": "impact-1", "text": NEW_IMPACT, "evidence_id": fact}]},
        {"approved": ["impact-1"]},
    ]
    complete = Mock(side_effect=[Completion(json.dumps(a)) for a in answers])
    editor = Editor(get_config().editor, complete=complete)
    digest = Digest([story])
    editor.repair(digest)
    evidence = story.watch_next_evidence
    editor.review(digest)
    assert story.why == NEW_IMPACT and story.why_evidence[0].url == url
    assert story.watch_next == WATCH and story.watch_next_evidence == evidence
    [request] = json.loads(complete.call_args_list[-2].args[1][-1]["content"])["stories"]
    assert request["missing"] == ["impact-1"] and request["approved"] == [WATCH]
    [check] = json.loads(complete.call_args.args[1][-1]["content"])["fields"]
    assert check["text"] == NEW_IMPACT and check["evidence"] == [FACT]


@pytest.mark.parametrize(
    "failure",
    [
        "duplicate",
        "overwrite",
        "uncited",
        "repeat",
        "veto",
        "timeout",
        "expired",
        "complete",
        "no source",
    ],
)
def test_retry_never_bypasses_review_or_overwrites_approved_fields(failure):
    budget = ModelBudget(10, 20)
    approved = {"watch-1"}
    sources = {"s1": FACT}
    row = {"id": "impact-1", "text": NEW_IMPACT, "evidence_id": "s1"}
    if failure == "overwrite":
        row["id"] = "watch-1"
    if failure == "uncited":
        row["evidence_id"] = "s2"
    if failure == "repeat":
        row["text"] = WHY
    if failure == "expired":
        budget.deadline = 0
    if failure == "complete":
        approved.add("impact-1")
    if failure == "no source":
        sources.clear()
    reply = Completion(json.dumps({"notes": [row, row] if failure == "duplicate" else [row]}))
    complete = Mock(
        side_effect=[
            reply,
            TimeoutError() if failure == "timeout" else Completion('{"approved":[]}'),
        ]
    )
    assert not retry_notes(
        [NoteContext(1, FACT, sources)],
        [Field("impact-1", WHY, [FACT]), Field("watch-1", WATCH, [FACT])],
        approved,
        writer="writer",
        reviewer="reviewer",
        budget=budget,
        complete=complete,
        max_tokens=1000,
    )
    assert complete.call_count == (
        0
        if failure in ("expired", "complete", "no source")
        else 2
        if failure in ("veto", "timeout")
        else 1
    )


def test_prose_filters_reject_teasers_and_repeated_frames():
    assert usable_headline("Northstar buys chip designer Meridian")
    assert not usable_headline("Northstar buys Meridian — here's why")
    assert stock_note("This could reshape the industry.", [])
    assert stock_note("Watch for signs of a slowdown.", ["Watch for signs of a deal."])
    assert not stock_note(WATCH, [WHY])


def test_watch_retry_uses_only_the_approved_impact_for_its_own_context():
    stories = [NoteContext(1, FACT, {"s1": FACT}), NoteContext(2, CONTEXT, {"s2": CONTEXT})]
    fields = [
        Field("impact-1", WHY, [FACT]),
        Field("impact-2", "Other impact", [CONTEXT]),
        Field("watch-2", "Other watch", [CONTEXT]),
    ]
    approved = {field.id for field in fields}
    response = {"notes": [{"id": "watch-1", "text": WATCH, "evidence_id": "s1"}]}
    complete = Mock(
        side_effect=[Completion(json.dumps(response)), Completion('{"approved":["watch-1"]}')]
    )
    result = retry_notes(
        stories,
        fields,
        approved,
        writer="writer",
        reviewer="reviewer",
        budget=ModelBudget(10, 20),
        complete=complete,
        max_tokens=1000,
    )
    assert result == {"watch-1": (WATCH, "s1")}
    [check] = json.loads(complete.call_args.args[1][-1]["content"])["fields"]
    assert check["context"] == f"{FACT} {WHY}"
