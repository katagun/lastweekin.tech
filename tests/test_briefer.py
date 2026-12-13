"""Tests for AI Daily's briefing step: the Briefer and the guards around its verdict."""

import json

import pytest
from conftest import make_article, make_story

from lastweekintech.briefer import THEMES, Briefer, brief_citations
from lastweekintech.config import AiBriefingSettings
from lastweekintech.domain import VerifiedSource
from lastweekintech.summarizer import Completion

FACTS = "The story describes an independently verified development."


def canned(payload, finish_reason=None):
    """A complete() that always answers with ``payload`` (dict → JSON)."""
    text = json.dumps(payload) if isinstance(payload, dict) else payload

    def complete(model, messages, max_tokens):
        return Completion(text=text, finish_reason=finish_reason)

    return complete


def make_briefer(payload, **settings):
    return Briefer(AiBriefingSettings(**settings), complete=canned(payload))


def pick(n, theme=THEMES[0], *, facts=FACTS, article=None, reference=None):
    article = article or candidate_article(n - 1, "Example")
    reference = reference or next(iter(brief_citations(article.title, article, 600)))
    claim = {"text": facts, "evidence_id": reference}
    return {
        "n": n,
        "theme": theme,
        "what_happened": [claim.copy()],
        "why_it_matters": [
            claim | {"text": f"Given that {facts[:-1]}, this could lower costs for customers."}
        ],
        "watch_next": [
            claim
            | {"text": f"Given that {facts[:-1]}, this could prompt competitors to cut prices."}
        ],
    }


def verdict_for(*ns):
    picks = [pick(n) for n in ns]
    return {"intro": picks[0]["what_happened"] if picks else [], "picks": picks}


def candidate_article(i, source):
    return make_article(title=f"story {i}", url=f"https://x/{i}", source=source, content=FACTS)


def pool(count=6, source="Example"):
    return [
        make_story(
            title=f"story {i}",
            score=100 - i,
            articles=[candidate_article(i, source)],
        )
        for i in range(count)
    ]


class TestBrief:
    @pytest.mark.parametrize(
        ("facts", "accepted"),
        [
            ("Northstar declined to acquire Meridian for 40 million dollars.", False),
            ("Meridian acquired Northstar for 40 million dollars.", False),
            ("Northstar bought Meridian for 40 million dollars.", True),
            ("Northstar purchased Meridian for 40 million dollars.", True),
            ("Meridian was acquired by Northstar for 40 million dollars.", True),
            ("Northstar was acquired by Meridian for 40 million dollars.", False),
        ],
    )
    def test_checks_each_claim_against_its_cited_sentence(self, facts, accepted):
        article = make_article(
            title="Northstar buys Meridian",
            content="Northstar acquired Meridian for 40 million dollars.",
        )
        candidate = make_story(title=article.title, articles=[article])
        proposed = pick(1, facts=facts, article=article)
        result = make_briefer({"picks": [proposed]}).brief([candidate], 1, 1, 0, [])
        if accepted:
            assert result is not None
            assert result.picks[0].what_happened == facts
        else:
            assert result is None

    def test_bindings_cannot_cite_another_articles_copy_of_the_same_sentence(self):
        candidates = pool(count=2)
        wrong_reference = pick(1, article=candidates[1].articles[0])
        assert make_briefer({"picks": [wrong_reference]}).brief(candidates, 1, 1, 0, []) is None

    @pytest.mark.parametrize("missing_reference", [False, True])
    def test_needs_a_matching_reference_for_each_sentence(self, missing_reference):
        candidate = pool(count=1)[0]
        article = candidate.articles[0]
        second = "The company named a new chief executive."
        article.content = f"{FACTS} {second}"
        first_id, second_id = brief_citations(candidate.title, article, 600)
        proposal = pick(1, article=article)
        proposal["what_happened"].append({
            "text": second,
            "evidence_id": None if missing_reference else first_id,
        })
        repaired = make_briefer({"picks": [proposal]}).brief([candidate], 1, 1, 0, [])
        assert repaired is not None
        assert repaired.picks[0].what_happened == FACTS
        assert repaired.picks[0].what_happened_evidence == (first_id,)

        proposal["what_happened"][1]["evidence_id"] = second_id
        result = make_briefer({"picks": [proposal]}).brief([candidate], 1, 1, 0, [])
        assert result is not None
        assert result.picks[0].what_happened == f"{FACTS} {second}"
        assert result.picks[0].what_happened_evidence == (first_id, second_id)

    def test_replaces_an_unsupported_pick_with_a_cited_reserve(self):
        unsupported = pick(1, facts="The story disputed an independently verified development.")
        payload = {
            "intro": "The unsupported story led the news.",
            "picks": [unsupported, pick(2)],
            "reserves": ["invalid optional pick", pick(3)],
        }
        result = make_briefer(payload).brief(pool(count=3), 2, 2, 0, [])
        assert result is not None
        assert [p.n for p in result.picks] == [2, 3]
        assert result.intro == ""

    def test_returns_the_picks_and_intro(self):
        briefer = make_briefer(verdict_for(2, 1, 3))
        verdict = briefer.brief(pool(), count=3, min_count=3, max_per_source=0, recent_titles=[])
        assert verdict is not None
        assert [p.n for p in verdict.picks] == [2, 1, 3]
        assert verdict.picks[0].theme == THEMES[0]
        assert verdict.picks[0].what_happened == FACTS
        assert verdict.intro == FACTS
        assert verdict.intro_evidence == verdict.picks[0].what_happened_evidence

    def test_accepts_a_pick_count_within_the_min_max_range(self):
        briefer = make_briefer(verdict_for(1, 2, 3, 4))
        verdict = briefer.brief(pool(), count=5, min_count=4, max_per_source=0, recent_titles=[])
        assert verdict is not None
        assert len(verdict.picks) == 4

    def test_rejects_a_pick_count_below_the_minimum(self):
        briefer = make_briefer(verdict_for(1, 2, 3))
        verdict = briefer.brief(pool(), count=5, min_count=4, max_per_source=0, recent_titles=[])
        assert verdict is None

    def test_does_not_lower_the_configured_floor_when_the_pool_is_sparse(self):
        def complete(*_):
            pytest.fail("A sparse pool cannot satisfy the configured floor")

        briefer = Briefer(AiBriefingSettings(), complete=complete)
        assert briefer.brief(pool(count=1), 5, 4, 2, []) is None

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("n", True),
            ("what_happened", {"summary": "A report"}),
        ],
    )
    def test_rejects_wrong_json_types(self, field, value):
        malformed = pick(1) | {field: value}
        briefer = make_briefer({"picks": [malformed]})
        assert briefer.brief(pool(count=1), 1, 1, 0, []) is None

    def test_ignores_malformed_optional_fields_and_keeps_the_factual_account(self):
        payload = {
            "intro": ["Intro"],
            "picks": [pick(1) | {"why_it_matters": None, "watch_next": 42, "evidence": []}],
        }
        result = make_briefer(payload).brief(pool(count=1), 1, 1, 0, [])
        assert result is not None
        [selected] = result.picks
        assert selected.what_happened == FACTS
        assert (result.intro, selected.why_it_matters, selected.watch_next) == (
            "",
            "",
            "",
        )

    def test_drops_intro_claims_outside_the_final_picks(self):
        payload = verdict_for(1, 2, 3)
        payload["intro"] = payload["picks"][2]["what_happened"]
        result = make_briefer(payload).brief(pool(), 2, 2, 0, [])
        assert result is not None
        assert [p.n for p in result.picks] == [1, 2]
        assert result.intro == "" and result.intro_evidence == ()

    def test_selecting_source_ids_recovers_the_four_story_floor_with_a_reserve(self):
        payload = verdict_for(1, 2, 3, 4, 5)
        payload["reserves"] = [payload["picks"].pop()]
        for row in payload["picks"] + payload["reserves"]:
            ref = row["what_happened"][0]["evidence_id"]
            row["what_happened"] = [ref, ref]
        payload["picks"][1]["what_happened"] = payload["picks"][0]["what_happened"]
        result = make_briefer(payload).brief(pool(), 4, 4, 0, [])
        assert result is not None
        assert [p.n for p in result.picks] == [1, 3, 4, 5]
        assert all(
            p.what_happened == FACTS and len(p.what_happened_evidence) == 1 for p in result.picks
        )
        payload["reserves"][0]["what_happened"] = ["unknown"]
        assert make_briefer(payload).brief(pool(), 4, 4, 0, []) is None

    def test_first_pass_composes_structured_notes_using_the_selected_source(self):
        payload = verdict_for(1)
        [row] = payload["picks"]
        ref = row["what_happened"][0]["evidence_id"]
        row["what_happened"] = [ref]
        row["why_it_matters"] = {"subject": "this", "outcome": "cut costs", "evidence_id": ref}
        row["watch_next"] = {"subject": "this", "outcome": "reach new markets", "evidence_id": ref}
        result = make_briefer(payload).brief(pool(), 1, 1, 0, [])
        assert result is not None
        [selected] = result.picks
        assert selected.why_it_matters.endswith("this could cut costs.")
        assert selected.watch_next.endswith("this could reach new markets.")
        assert selected.why_it_matters_evidence == selected.watch_next_evidence == (ref,)

    def test_factual_repetition_requests_distinct_implications(self):
        payload = verdict_for(1)
        row = payload["picks"][0]
        row["why_it_matters"] = row["watch_next"] = row["what_happened"]
        calls = []

        def complete(_model, messages, _max_tokens):
            data = json.loads(messages[1]["content"])
            calls.append(data)
            if "candidates" in data:
                return Completion(text=json.dumps(payload))
            note = {
                "subject": "this",
                "outcome": "reduce costs for buyers",
                "evidence_id": row["what_happened"][0]["evidence_id"],
            }
            return Completion(
                text=json.dumps({"picks": [{"n": 1, "why_it_matters": note, "watch_next": note}]})
            )

        result = Briefer(AiBriefingSettings(), complete=complete).brief(pool(), 1, 1, 0, [])
        assert calls[1]["stories"][0]["missing"] == ["why_it_matters", "watch_next"]
        assert result.picks[0].why_it_matters.endswith("could reduce costs for buyers.")
        assert not result.picks[0].watch_next

    def test_does_not_request_editorial_repair_for_a_complete_briefing(self):
        calls = []

        def complete(model, messages, max_tokens):
            calls.append(json.loads(messages[1]["content"]))
            return Completion(text=json.dumps(verdict_for(1)))

        result = Briefer(AiBriefingSettings(), complete=complete).brief(pool(), 1, 1, 0, [])
        assert result is not None
        assert len(calls) == 1 and "candidates" in calls[0]
        assert result.intro and result.picks[0].why_it_matters and result.picks[0].watch_next

    def test_editorial_repair_preserves_existing_notes_and_targets_only_open_gaps(self):
        article = make_article(
            title="Northstar buys Meridian",
            content="Northstar acquired Meridian for 40 million dollars.",
        )
        candidates = [make_story(title=article.title, articles=[article]), *pool(1)]
        proposal = pick(1, article=article, facts=article.content)
        note = proposal["why_it_matters"][0]
        original = note["text"]
        ref = note["evidence_id"]
        unselected = next(iter(brief_citations("story 0", candidates[1].articles[0], 600)))
        proposal["watch_next"] = [
            note | {"text": "Meridian acquired Northstar for 40 million dollars."}
        ]
        calls = []
        responses = iter([
            {"picks": [proposal], "intro": []},
            {
                "intro": [unselected, ref],
                "picks": [
                    {
                        "n": 1,
                        "why_it_matters": {
                            "evidence_id": ref,
                            "subject": "Northstar",
                            "outcome": "expand",
                        },
                        "watch_next": {
                            "evidence_id": ref,
                            "subject": "Northstar",
                            "outcome": "reach 500 new markets",
                        },
                    }
                ],
            },
            {
                "picks": [
                    {
                        "n": 1,
                        "theme": "Companies",
                        "what_happened": [],
                        "watch_next": {
                            "evidence_id": ref,
                            "subject": "Northstar",
                            "outcome": "face closer scrutiny",
                        },
                    }
                ]
            },
        ])

        def complete(model, messages, max_tokens):
            calls.append((model, json.loads(messages[1]["content"]), max_tokens))
            return Completion(text=json.dumps(next(responses)))

        settings = AiBriefingSettings(model_name="test/primary", fallback_models=["test/backup"])
        briefer = Briefer(settings, complete=complete)
        result = briefer.brief(candidates, 1, 1, 0, [])
        assert result is not None
        [selected] = result.picks
        assert [model for model, _, _ in calls] == ["test/primary", "test/primary", "test/backup"]
        _, first, first_tokens = calls[1]
        _, second, second_tokens = calls[2]
        assert first_tokens == second_tokens < settings.max_tokens
        assert first["needs_intro"] and not second["needs_intro"]
        assert [row["n"] for row in first["stories"]] == [1]
        assert first["stories"][0]["missing"] == second["stories"][0]["missing"] == ["watch_next"]
        assert unselected not in first["stories"][0]["source_sentences"]
        assert result.intro == article.content and result.intro_evidence == (ref,)
        assert selected.theme == proposal["theme"] and selected.what_happened == article.content
        assert selected.what_happened_evidence == (ref,)
        assert selected.why_it_matters == original and selected.why_it_matters_evidence == (ref,)
        assert selected.watch_next.endswith("Northstar could face closer scrutiny.")
        assert selected.watch_next_evidence == (ref,)

    def test_editorial_repair_stops_at_the_selection_stage_deadline(self):
        calls = []

        def complete(model, messages, max_tokens):
            calls.append(model)
            briefer.budget.deadline = 0
            return Completion(text=json.dumps({"picks": [pick(1) | {"watch_next": []}]}))

        briefer = Briefer(AiBriefingSettings(), complete=complete)
        result = briefer.brief(pool(), 1, 1, 0, [])
        assert result is not None
        assert len(calls) == 1
        assert result.picks[0].what_happened == FACTS
        assert result.picks[0].why_it_matters.endswith("could lower costs for customers.")
        assert not result.intro and not result.picks[0].watch_next

    def test_rejects_distinct_indices_with_the_same_normalized_article_link(self):
        candidates = pool(count=2)
        candidates[1].articles[0].url = candidates[0].articles[0].url + "?utm_source=rss"
        assert make_briefer(verdict_for(1, 2)).brief(candidates, 2, 2, 0, []) is None

    def test_tries_the_next_model_after_an_unsupported_figure(self):
        candidate = pool(count=1)[0]
        candidate.articles[0].content = "The project completed a successful external review."
        article = candidate.articles[0]
        bad = pick(
            1, article=article, facts="The project completed 731 trials during external review."
        )
        good = pick(1, article=article, facts=article.content)
        answers = iter([bad, good])
        briefer = Briefer(
            AiBriefingSettings(model_name="test/primary", fallback_models=["test/backup"]),
            complete=lambda *_: Completion(text=json.dumps({"picks": [next(answers)]})),
        )
        result = briefer.brief([candidate], 1, 1, 0, [])
        assert result is not None and result.picks[0].what_happened == article.content
        assert briefer.last_model == "test/backup"

    def test_rejects_an_unrelated_article_excerpt(self):
        candidate = make_story(title="Nvidia introduces an inference accelerator")
        candidate.articles[0].content = "The city issued a new guide to public parks."
        proposed = pick(1, facts="Nvidia announced a new inference accelerator.")
        assert make_briefer({"picks": [proposed]}).brief([candidate], 1, 1, 0, []) is None

    def test_truncates_an_overlong_list_to_print_order(self):
        # A model asked for "4-5" that answers with 6 is being generous, not
        # wrong — mirrors editor.py's identical tolerance. Observed live: every
        # configured model returned more than max_count on a heavy AI-news day,
        # and the stricter reject-instead-of-truncate behavior burned the whole
        # fallback chain for it.
        briefer = make_briefer(verdict_for(1, 2, 3, 4, 5, 6))
        verdict = briefer.brief(pool(), count=5, min_count=4, max_per_source=0, recent_titles=[])
        assert verdict is not None
        assert [p.n for p in verdict.picks] == [1, 2, 3, 4, 5]

    def test_records_which_model_answered(self):
        briefer = make_briefer(verdict_for(1, 2), model_name="test/briefer")
        briefer.brief(pool(), count=2, min_count=2, max_per_source=0, recent_titles=[])
        assert briefer.last_model == "test/briefer"

    def test_records_the_token_usage_of_the_answering_model(self):
        def complete(model, messages, max_tokens):
            return Completion(
                text=json.dumps(verdict_for(1, 2)),
                completion_tokens=5100,
                reasoning_tokens=4800,
            )

        briefer = Briefer(AiBriefingSettings(), complete=complete)
        briefer.brief(pool(), count=2, min_count=2, max_per_source=0, recent_titles=[])
        assert briefer.last_completion_tokens == 5100
        assert briefer.last_reasoning_tokens == 4800

    def test_tolerates_prose_around_the_json(self):
        answer = f"Here is the briefing:\n```json\n{json.dumps(verdict_for(1, 2))}\n```"
        briefer = make_briefer(answer)
        verdict = briefer.brief(pool(), count=2, min_count=2, max_per_source=0, recent_titles=[])
        assert verdict is not None

    @pytest.mark.parametrize(
        "payload",
        [
            "not json at all",
            {"intro": "x", "picks": "not a list"},
            verdict_for(1),  # below min_count=2
            verdict_for(1, 1),  # duplicate pick
            verdict_for(1, 99),  # out of range
            {
                "picks": [
                    {
                        "n": 1,
                        "theme": "Not A Real Theme",
                        "what_happened": "x",
                        "why_it_matters": "y",
                        "watch_next": "z",
                    },
                    pick(2),
                ]
            },
            {
                "picks": [
                    {
                        "n": 1,
                        "theme": THEMES[0],
                        "what_happened": "",
                        "why_it_matters": "y",
                        "watch_next": "z",
                    },
                    pick(2),
                ]
            },
        ],
    )
    def test_an_unusable_verdict_yields_none(self, payload):
        briefer = make_briefer(payload)
        assert (
            briefer.brief(pool(), count=2, min_count=2, max_per_source=0, recent_titles=[]) is None
        )

    def test_rejects_a_verdict_that_breaks_the_source_cap(self):
        # Every candidate shares the same source, so a cap of 1 with 2 picks
        # can never be satisfied.
        briefer = make_briefer(verdict_for(1, 2))
        verdict = briefer.brief(
            pool(source="OneOutlet"), count=2, min_count=2, max_per_source=1, recent_titles=[]
        )
        assert verdict is None

    def test_a_zero_max_per_source_disables_the_cap(self):
        briefer = make_briefer(verdict_for(1, 2))
        verdict = briefer.brief(
            pool(source="OneOutlet"), count=2, min_count=2, max_per_source=0, recent_titles=[]
        )
        assert verdict is not None

    @pytest.mark.parametrize(
        ("publishers", "accepted"),
        [(["publisher.co.uk"] * 3, False), (["one.com", "two.com", "three.com"], True)],
    )
    def test_hacker_news_links_count_by_verified_publisher(self, publishers, accepted):
        candidates = pool(count=3, source="Hacker News")
        for story, publisher in zip(candidates, publishers, strict=True):
            story.articles[0].verification = VerifiedSource(publisher, "page_published", ())
        verdict = make_briefer(verdict_for(1, 2, 3)).brief(
            candidates, count=3, min_count=3, max_per_source=1, recent_titles=[]
        )
        assert (verdict is not None) == accepted

    def test_rejects_a_verdict_that_picks_a_candidate_with_no_article_text(self):
        # Candidate 2 has no article body, so a verdict picking it must be
        # discarded even though it is otherwise well-formed.
        candidates = pool(count=2)
        candidates[1] = make_story(
            title="story 1",
            score=99,
            articles=[make_article(title="story 1", url="https://x/1", content=None)],
        )
        briefer = make_briefer(verdict_for(1, 2))
        verdict = briefer.brief(
            candidates, count=2, min_count=2, max_per_source=0, recent_titles=[]
        )
        assert verdict is None

    def test_falls_back_across_models(self):
        answers = iter([RuntimeError("down"), json.dumps(verdict_for(1, 2))])

        def complete(model, messages, max_tokens):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return Completion(text=answer)

        briefer = Briefer(
            AiBriefingSettings(model_name="a/primary", fallback_models=["b/backup"]),
            complete=complete,
        )
        verdict = briefer.brief(pool(), count=2, min_count=2, max_per_source=0, recent_titles=[])
        assert verdict is not None
        assert briefer.last_model == "b/backup"

    def test_an_empty_pool_yields_none_without_a_model_call(self):
        def complete(model, messages, max_tokens):
            raise AssertionError("should not be called")

        briefer = Briefer(AiBriefingSettings(), complete=complete)
        assert briefer.brief([], count=3, min_count=2, max_per_source=0, recent_titles=[]) is None

    def test_the_prompt_lists_recent_titles_to_avoid(self):
        seen = {}

        def complete(model, messages, max_tokens):
            seen["system"] = messages[0]["content"]
            seen["user"] = json.loads(messages[1]["content"])
            return Completion(text=json.dumps(verdict_for(1, 2)))

        Briefer(AiBriefingSettings(), complete=complete).brief(
            pool(),
            count=2,
            min_count=2,
            max_per_source=0,
            recent_titles=["Yesterday's big story"],
        )
        assert "Yesterday's big story" not in seen["system"]
        assert seen["user"]["recently_covered"] == ["Yesterday's big story"]

    def test_the_prompt_shows_signals_and_marks_missing_bodies(self):
        seen = {}

        def complete(model, messages, max_tokens):
            seen["prompt"] = messages[1]["content"]
            return Completion(text=json.dumps(verdict_for(1, 2)))

        rich = make_story(
            title="Covered everywhere",
            score=5,
            articles=[
                make_article(
                    title="Covered everywhere",
                    hn_points=400,
                    content="The release was covered everywhere.",
                )
            ],
        )
        rich.consensus = True
        bare = make_story(
            title="Paywalled thing",
            score=4,
            articles=[make_article(title="Paywalled thing", content=None)],
        )
        Briefer(AiBriefingSettings(), complete=complete).brief(
            [rich, bare], count=2, min_count=2, max_per_source=0, recent_titles=[]
        )
        first, second = json.loads(seen["prompt"])["candidates"]
        assert first["hn_points"] == 400 and first["press_consensus"] is True
        [sentence] = first["source_sentences"]
        assert sentence["text"] == "The release was covered everywhere."
        assert sentence["evidence_id"] in brief_citations(rich.title, rich.articles[0], 600)
        assert second["source_sentences"] == []

    def test_the_prompt_shows_the_exact_source_the_cap_will_enforce(self):
        # Live models tripped the per-source cap on their first try despite
        # visibly spreading picks across outlets, because the prompt used to
        # list every outlet a multi-source story had ("outlets: A, B, C")
        # while the cap counts one resolved representative source per story
        # — a mismatch a model has no way to predict. The prompt must show
        # exactly the publisher the cap will count against.
        multi_source = make_story(
            title="Covered by several outlets",
            articles=[
                make_article(title="Covered by several outlets", source="Ars Technica"),
                make_article(
                    title="Covered by several outlets", source="Hacker News", hn_points=500
                ),
            ],
        )
        multi_source.articles[1].verification = VerifiedSource("site.com", "page_published", ())
        seen = {}

        def complete(model, messages, max_tokens):
            seen["prompt"] = messages[1]["content"]
            return Completion(text=json.dumps(verdict_for(1)))

        Briefer(AiBriefingSettings(), complete=complete).brief(
            [multi_source], count=1, min_count=1, max_per_source=0, recent_titles=[]
        )
        assert json.loads(seen["prompt"])["candidates"][0]["source"] == "site.com"
