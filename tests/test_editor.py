"""Tests for editorial selection: the Editor and the guards around its verdict."""

import json
import xml.etree.ElementTree as ET

import pytest
from conftest import make_article, make_story

from lastweekintech import pipeline
from lastweekintech.config import EditorSettings
from lastweekintech.editor import Editor, EditorVerdict, Pick
from lastweekintech.summarizer import Completion


def canned(payload, finish_reason=None):
    """A complete() that always answers with ``payload`` (dict → JSON)."""
    text = json.dumps(payload) if isinstance(payload, dict) else payload

    def complete(model, messages, max_tokens):
        return Completion(text=text, finish_reason=finish_reason)

    return complete


def make_editor(payload, **settings):
    return Editor(EditorSettings(**settings), complete=canned(payload))


def verdict_for(*ns):
    return {
        "intro": [{"text": "A big week.", "evidence_id": "intro-reference"}],
        "picks": [
            {"n": n, "why": [{"text": f"Why story {n} matters.", "evidence_id": f"ref-{n}"}]}
            for n in ns
        ],
    }


def pool(count=6):
    return [make_story(title=f"story {i}", score=100 - i) for i in range(count)]


class TestEditorApiUsage:
    """The mapping from an OpenAI-shaped response onto Completion.

    Every other test injects ``complete`` and so never exercises this, but it
    is where the usage numbers actually come from: ``reasoning_tokens`` is
    nested a level down, and providers may omit ``usage`` altogether.
    """

    class FakeCompletions:
        def __init__(self, response):
            self.response = response

        def create(self, **kwargs):
            return self.response

    class FakeClient:
        def __init__(self, response):
            self.chat = type(
                "Chat", (), {"completions": TestEditorApiUsage.FakeCompletions(response)}
            )()

    @staticmethod
    def response(usage):
        message = type("Message", (), {"content": '{"intro": "i", "picks": []}'})()
        choice = type("Choice", (), {"message": message, "finish_reason": "stop"})()
        return type("Response", (), {"choices": [choice], "usage": usage})()

    def editor_with(self, usage):
        editor = Editor(EditorSettings(), complete=lambda m, msg, mt: Completion(text=""))
        editor._client = self.FakeClient(self.response(usage))
        return editor

    def test_maps_completion_and_reasoning_tokens_from_the_response(self):
        details = type("Details", (), {"reasoning_tokens": 6800})()
        usage = type(
            "Usage", (), {"completion_tokens": 7100, "completion_tokens_details": details}
        )()
        completion = self.editor_with(usage)._complete_via_api("m", [], 8000)
        assert completion.completion_tokens == 7100
        assert completion.reasoning_tokens == 6800

    def test_tolerates_a_response_that_reports_no_usage(self):
        completion = self.editor_with(None)._complete_via_api("m", [], 8000)
        assert completion.completion_tokens is None
        assert completion.reasoning_tokens is None

    def test_tolerates_usage_without_reasoning_details(self):
        usage = type("Usage", (), {"completion_tokens": 120, "completion_tokens_details": None})()
        completion = self.editor_with(usage)._complete_via_api("m", [], 8000)
        assert completion.completion_tokens == 120
        assert completion.reasoning_tokens is None


class TestEditorSelect:
    def test_returns_the_picks_and_intro(self):
        editor = make_editor(verdict_for(2, 1, 3))
        verdict = editor.select(pool(), count=3, min_ai=0, max_per_source=2)
        assert verdict is not None
        assert [p.n for p in verdict.picks] == [2, 1, 3]
        assert verdict.picks[0].why == "Why story 2 matters."
        assert verdict.picks[0].why_evidence == ("ref-2",)
        assert verdict.intro == "A big week."
        assert verdict.intro_evidence == ("intro-reference",)

    def test_keeps_valid_headlines_without_losing_picks_with_bad_copy(self):
        data = verdict_for(2, 1, 3)
        title = "Company lowers wholesale cost of processors starting in June"
        for row, headline in zip(data["picks"], [title, "Too short", None], strict=True):
            row["headline"] = headline
        verdict = make_editor(data).select(pool(), count=3, min_ai=0, max_per_source=2)
        assert [p.headline for p in verdict.picks] == [title, "", ""]

    def test_records_which_model_answered(self):
        editor = make_editor(verdict_for(1, 2), model_name="test/editor")
        editor.select(pool(), count=2, min_ai=0, max_per_source=0)
        assert editor.last_model == "test/editor"

    def test_records_the_token_usage_of_the_answering_model(self):
        # The budget must cover the model's reasoning as well as its JSON, so
        # the headroom is only knowable if the usage is carried out of the call.
        def complete(model, messages, max_tokens):
            return Completion(
                text=json.dumps(verdict_for(1, 2)),
                completion_tokens=7100,
                reasoning_tokens=6800,
            )

        editor = Editor(EditorSettings(), complete=complete)
        editor.select(pool(), count=2, min_ai=0, max_per_source=0)
        assert editor.last_completion_tokens == 7100
        assert editor.last_reasoning_tokens == 6800

    def test_logs_the_token_spend_against_the_budget(self, caplog):
        # Run metrics are not written on a dry run (main.py), so a log line is
        # the only way the headroom is visible in the cheapest place to look.
        def complete(model, messages, max_tokens):
            return Completion(
                text=json.dumps(verdict_for(1, 2)),
                completion_tokens=7100,
                reasoning_tokens=6800,
            )

        editor = Editor(EditorSettings(max_tokens=8000), complete=complete)
        with caplog.at_level("INFO"):
            editor.select(pool(), count=2, min_ai=0, max_per_source=0)
        spend = [r.message for r in caplog.records if "7100" in r.message]
        assert spend, f"no line reporting the spend in {[r.message for r in caplog.records]}"
        assert "6800" in spend[0] and "8000" in spend[0]

    def test_token_usage_is_none_when_the_model_reports_none(self):
        editor = make_editor(verdict_for(1, 2))
        editor.select(pool(), count=2, min_ai=0, max_per_source=0)
        assert editor.last_completion_tokens is None
        assert editor.last_reasoning_tokens is None

    def test_tolerates_prose_around_the_json(self):
        answer = f"Here is my edition:\n```json\n{json.dumps(verdict_for(1, 2))}\n```"
        editor = make_editor(answer)
        assert editor.select(pool(), count=2, min_ai=0, max_per_source=0) is not None

    def test_truncates_an_overlong_list_to_print_order(self):
        editor = make_editor(verdict_for(1, 2, 3, 4, 5))
        verdict = editor.select(pool(), count=3, min_ai=0, max_per_source=0)
        assert [p.n for p in verdict.picks] == [1, 2, 3]

    @pytest.mark.parametrize(
        "payload",
        [
            "not json at all",
            {"intro": "x", "picks": "not a list"},
            verdict_for(1),  # too few picks
            verdict_for(1, 1, 2),  # duplicate pick
            verdict_for(1, 2, 99),  # out of range
            {"picks": [{"n": "one", "why": "strings are not indices"}, {"n": 2}, {"n": 3}]},
        ],
    )
    def test_an_unusable_verdict_yields_none(self, payload):
        editor = make_editor(payload)
        assert editor.select(pool(), count=3, min_ai=0, max_per_source=0) is None

    def test_falls_back_across_models(self):
        answers = iter([RuntimeError("down"), json.dumps(verdict_for(1, 2))])

        def complete(model, messages, max_tokens):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return Completion(text=answer)

        editor = Editor(
            EditorSettings(model_name="a/primary", fallback_models=["b/backup"]),
            complete=complete,
        )
        assert editor.select(pool(), count=2, min_ai=0, max_per_source=0) is not None
        assert editor.last_model == "b/backup"

    def test_an_empty_pool_yields_none_without_a_model_call(self):
        def complete(model, messages, max_tokens):
            raise AssertionError("should not be called")

        editor = Editor(EditorSettings(), complete=complete)
        assert editor.select([], count=3, min_ai=0, max_per_source=0) is None

    def test_the_prompt_shows_signals_and_marks_missing_bodies(self):
        seen = {}

        def complete(model, messages, max_tokens):
            seen["prompt"] = messages[1]["content"]
            return Completion(text=json.dumps(verdict_for(1, 2)))

        rich = make_story(
            title="Covered everywhere",
            score=5,
            articles=[make_article(title="Covered everywhere", hn_points=400)],
        )
        rich.consensus = True
        bare = make_story(
            title="Paywalled thing",
            score=4,
            articles=[make_article(title="Paywalled thing", content=None)],
        )
        Editor(EditorSettings(), complete=complete).select(
            [rich, bare], count=2, min_ai=0, max_per_source=0
        )
        assert "400 HN points" in seen["prompt"]
        assert "press consensus" in seen["prompt"]
        assert "NO ARTICLE TEXT AVAILABLE" in seen["prompt"]


class TestSelectEdition:
    def test_keeps_the_editors_print_order(self):
        candidates = pool(5)
        verdict = EditorVerdict(picks=[Pick(n=4, why="w4"), Pick(n=1), Pick(n=2)])
        selected = pipeline.select_edition(candidates, verdict, count=3, min_ai=0)
        assert [s.title for s in selected] == ["story 3", "story 0", "story 1"]

    def test_selection_leaves_unverified_editorial_text_out_of_the_story(self):
        candidates = pool(3)
        verdict = EditorVerdict(picks=[Pick(n=1, why="the case"), Pick(n=2, why="")])
        selected = pipeline.select_edition(candidates, verdict, count=2, min_ai=0)
        assert selected[0].why is None
        assert selected[1].why is None

    def test_the_source_cap_still_binds_the_editor(self):
        candidates = [
            make_story(
                title=f"a{i}",
                score=10 - i,
                articles=[make_article(title=f"a{i}", url=f"https://a/{i}", source="A")],
            )
            for i in range(3)
        ]
        candidates.append(
            make_story(
                title="b0",
                score=1,
                articles=[make_article(title="b0", url="https://b/0", source="B")],
            )
        )
        verdict = EditorVerdict(picks=[Pick(n=1), Pick(n=2), Pick(n=3)])
        selected = pipeline.select_edition(candidates, verdict, count=3, min_ai=0, max_per_source=2)
        assert [s.title for s in selected] == ["a0", "a1", "b0"]

    def test_the_ai_floor_still_binds_the_editor(self):
        candidates = [*pool(3), make_story(title="ai story", category="AI", score=1)]
        verdict = EditorVerdict(picks=[Pick(n=1), Pick(n=2), Pick(n=3)])
        selected = pipeline.select_edition(candidates, verdict, count=3, min_ai=1)
        assert sum(s.category == "AI" for s in selected) == 1

    def test_a_bodyless_pick_yields_to_a_summarizable_story(self):
        bodyless = make_story(
            title="paywalled", score=9, articles=[make_article(title="paywalled", content=None)]
        )
        candidates = [bodyless, *pool(3)]
        verdict = EditorVerdict(picks=[Pick(n=1), Pick(n=2), Pick(n=3)])
        selected = pipeline.select_edition(candidates, verdict, count=3, min_ai=0)
        assert "paywalled" not in {s.title for s in selected}


class TestBuildDigestWithEditor:
    class FakeEditor:
        def __init__(self, verdict):
            self.verdict = verdict
            self.last_model = "fake/editor"
            self.last_completion_tokens = None
            self.last_reasoning_tokens = None
            self.max_tokens = 0

        def select(self, candidates, count, min_ai, max_per_source):
            return self.verdict

    def run(self, config, editor, parse, download=lambda url: f"body for {url}"):
        from test_build_digest import FakeSummarizer, small_config

        from lastweekintech.metrics import RunMetrics

        record = RunMetrics()
        digest = pipeline.build_digest(
            small_config(config),
            FakeSummarizer(),
            now=__import__("conftest").NOW,
            parse=parse,
            download=download,
            hn_fetch=lambda url, params: {"hits": []},
            editor=editor,
            delay=0,
            metrics=record,
        )
        return digest, record

    def test_publishes_weekly_notes_and_intro_only_with_their_cited_claims(self, config, tmp_path):
        from test_build_digest import feeds_for, unique_entries

        parse = feeds_for({"ars": unique_entries(5), "wired": []})
        source = "Northstar acquired Meridian for 40 million dollars."
        supported = "Northstar could integrate Meridian into its business."
        watch = "Will Northstar retain Meridian employees?"
        unsupported = "Meridian acquired Northstar for 40 million dollars."

        def complete(_model, messages, _max_tokens):
            first, second, third, *_ = json.loads(messages[1]["content"])["candidates"]
            first_ref, second_ref, third_ref = [
                candidate["source_sentences"][0]["evidence_id"]
                for candidate in (first, second, third)
            ]
            return Completion(
                text=json.dumps({
                    "picks": [
                        {
                            "n": 3,
                            "why": [{"text": supported, "evidence_id": third_ref}],
                            "watch_next": {"text": watch, "evidence_id": third_ref},
                        },
                        {"n": 1, "why": [{"text": unsupported, "evidence_id": first_ref}]},
                        {
                            "n": 2,
                            "why": [{"text": supported, "evidence_id": first_ref}],
                            "watch_next": {"text": watch, "evidence_id": first_ref},
                        },
                    ],
                    "intro": [
                        {"text": unsupported, "evidence_id": third_ref},
                        {"text": source, "evidence_id": second_ref},
                        {"text": supported, "evidence_id": third_ref},
                    ],
                })
            )

        editor = Editor(config.editor, complete=complete)
        digest, record = self.run(config, editor, parse, download=lambda _: source)
        assert digest.intro == source
        assert len(digest.stories) == 3
        assert [story.why for story in digest.stories] == [supported, None, None]
        assert [story.watch_next for story in digest.stories] == [watch, None, None]
        assert record.editor_used

        edition = pipeline.build_edition(
            digest.stories, "2026-08-10", intro=digest.intro, intro_evidence=digest.intro_evidence
        )
        [first_story, _, third_story] = edition["stories"]
        assert [ref["url"] for ref in edition["intro_evidence"]] == [
            third_story["url"],
        ]
        [reference] = first_story["why_evidence"]
        assert reference["url"] == first_story["url"]
        assert first_story["watch_next_evidence"] == [reference]

        pipeline.generate_site([edition], tmp_path)
        html = (tmp_path / "index.html").read_text()
        feed = ET.parse(tmp_path / "feed.xml").getroot().findtext("{*}entry/{*}content")  # noqa: S314
        assert feed is not None
        dated = (tmp_path / "archive/2026-08-10.html").read_text()
        for output in (html, feed, dated):
            assert output.count("What to watch") == 1 and watch in output
            assert "Why it matters" in output and supported in output and unsupported not in output
            assert "Source 1" not in output
            assert f'href="{third_story["url"]}">{third_story["source"]}</a>' in output

    def test_records_the_editor_token_budget_and_usage(self, config):
        # Without the budget alongside the usage, a number like 7100 says
        # nothing about how close the run came to being truncated.
        from test_build_digest import feeds_for, unique_entries

        parse = feeds_for({"ars": unique_entries(5), "wired": []})
        editor = self.FakeEditor(EditorVerdict(picks=[Pick(n=1), Pick(n=2), Pick(n=3)]))
        editor.last_completion_tokens = 7100
        editor.last_reasoning_tokens = 6800
        editor.max_tokens = 8000
        _, record = self.run(config, editor, parse)
        assert record.editor_completion_tokens == 7100
        assert record.editor_reasoning_tokens == 6800
        assert record.editor_max_tokens == 8000

    def test_a_failed_editor_falls_back_to_the_ranking(self, config):
        from test_build_digest import feeds_for, unique_entries

        parse = feeds_for({"ars": unique_entries(5), "wired": []})
        digest, record = self.run(config, self.FakeEditor(None), parse)
        assert digest.intro is None
        assert len(digest.stories) == 3
        assert not record.editor_used

    def test_weekly_repair_preserves_the_lineup_when_the_budget_runs_out(self, config):
        from test_build_digest import feeds_for, unique_entries

        calls = []

        def complete(model, _messages, _max_tokens):
            calls.append(model)
            editor.budget.deadline = 0
            return Completion(text=json.dumps({"picks": [{"n": n} for n in (1, 2, 3)]}))

        editor = Editor(config.editor, complete=complete)
        digest, record = self.run(
            config,
            editor,
            feeds_for({"ars": unique_entries(5)}),
            download=lambda _: "The researchers released a new product after completing the tests.",
        )
        assert len(calls) == 1 and record.editor_used
        assert not digest.intro and len(digest.stories) == 3
        assert all(story.summary and not story.why for story in digest.stories)

    def test_repairs_final_lineup_after_overrides_without_cross_story_citations(self, config):
        from test_build_digest import entry, feeds_for, unique_entries

        parse = feeds_for({
            "ars": [
                *unique_entries(5),
                entry("OpenAI releases new models", "https://ars.example/ai", age_hours=20),
            ]
        })
        fact = "The researchers released a new product after completing the tests."
        calls = []

        def complete(_model, messages, _max_tokens):
            data = json.loads(messages[1]["content"])
            calls.append(data)
            if "candidates" in data:
                return Completion(text=json.dumps({"picks": [{"n": n} for n in (1, 2, 3)]}))
            rows = data["stories"]
            notes = []
            for row in rows:
                key = next(iter(row["source_sentences"]))
                if row["n"] == 2:
                    key = next(iter(rows[0]["source_sentences"])) if len(rows) > 1 else "unknown"
                notes.append({
                    "n": row["n"],
                    "why": {
                        "evidence_id": key,
                        "text": "This could encourage independent tests by buyers.",
                    },
                })
            return Completion(
                text=json.dumps({
                    "intro": [next(iter(rows[-1]["source_sentences"]))],
                    "picks": notes,
                })
            )

        digest, record = self.run(
            config, Editor(config.editor, complete=complete), parse, download=lambda _: fact
        )
        assert record.editor_overridden == 1
        assert [row["title"] for row in calls[1]["stories"]] == [
            story.title for story in digest.stories
        ]
        assert digest.intro == fact
        assert digest.intro_evidence[0].url == digest.stories[-1].articles[0].url
        assert digest.stories[1].why is None
        for story in (digest.stories[0], digest.stories[2]):
            assert story.why == "This could encourage independent tests by buyers."
            assert story.why_evidence[0].url == story.articles[0].url

    def test_keeps_only_intro_claims_from_picks_that_survive_the_guards(self, config):
        from test_build_digest import entry, feeds_for, unique_entries

        config.digest.repeat_lookback_weeks = 0
        parse = feeds_for({
            "ars": [
                *unique_entries(5),
                entry("OpenAI releases new models", "https://ars.example/ai", age_hours=20),
            ]
        })
        claim = "The researchers released a new product after completing the tests."

        def complete(_model, messages, _max_tokens):
            candidates = json.loads(messages[1]["content"])["candidates"]
            return Completion(
                text=json.dumps({
                    "picks": [{"n": n} for n in (1, 2, 3)],
                    "intro": [candidate["source_sentences"][0] for candidate in candidates[:3]],
                })
            )

        digest, record = self.run(
            config, Editor(config.editor, complete=complete), parse, download=lambda _: claim
        )
        assert record.editor_overridden == 1
        assert digest.intro == claim
        assert len(digest.intro_evidence) == 1
        assert {reference.url for reference in digest.intro_evidence} <= {
            article.url for story in digest.stories for article in story.articles
        }
        assert record.ai_promoted == 1
