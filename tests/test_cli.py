"""Tests for the CLI wiring, especially the publish gate."""

import json
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, time
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin

import pytest
from conftest import make_article, make_story
from lxml import html
from typer.testing import CliRunner

from lastweekintech import main
from lastweekintech.briefer import brief_citations
from lastweekintech.domain import AiBrief, Digest, EvidenceReference, SummaryEvidence
from lastweekintech.evidence import source_citations

runner = CliRunner()


@pytest.fixture
def stub_pipeline(monkeypatch, config):
    """Run the CLI against a canned digest instead of the network."""

    def stories(count=7, missing=0):
        built = []
        for i in range(count):
            article = make_article(
                url=f"https://example.com/{i}",
                content="The weekly reports cover developments in technology and business.",
            )
            story = make_story(
                title=f"Story {i}",
                score=100 - i,
                articles=[article],
            )
            if i >= missing:
                story.summary = article.content
                story.summary_evidence = SummaryEvidence(article.url, article.content, "stub")
            built.append(story)
        return built

    state = {"stories": stories()}
    monkeypatch.setattr(main, "get_config", lambda path=None: config)
    monkeypatch.setattr(main, "Summarizer", lambda settings: object())
    monkeypatch.setattr(main, "Editor", lambda settings: object())
    monkeypatch.setattr(
        main.pipeline,
        "build_digest",
        lambda *a, **k: main.pipeline.Digest(stories=state["stories"]),
    )
    state["make"] = stories
    return state


def invoke(tmp_path, *args):
    return runner.invoke(
        main.app,
        ["run", "--data-dir", str(tmp_path / "data"), "--site-dir", str(tmp_path), *args],
    )


class TestRun:
    def test_publishes_a_good_digest(self, tmp_path, stub_pipeline):
        result = invoke(tmp_path, "--week", "2026-08-10")
        assert result.exit_code == 0
        assert (tmp_path / "index.html").exists()
        assert (tmp_path / "data" / "archive" / "2026-08-10.json").exists()

    def test_refuses_to_publish_a_broken_digest(self, tmp_path, stub_pipeline):
        stub_pipeline["stories"] = stub_pipeline["make"](count=7, missing=5)
        result = invoke(tmp_path, "--week", "2026-08-10")
        assert result.exit_code != 0
        assert not (tmp_path / "index.html").exists()

    def test_keeps_the_previous_edition_when_the_gate_fails(self, tmp_path, stub_pipeline):
        invoke(tmp_path, "--week", "2026-08-03")
        stub_pipeline["stories"] = stub_pipeline["make"](count=2)
        invoke(tmp_path, "--week", "2026-08-10")
        assert json.loads((tmp_path / "data" / "latest.json").read_text())["week"] == "2026-08-03"

    def test_skip_gate_allows_an_incomplete_edition(self, tmp_path, stub_pipeline):
        stub_pipeline["stories"] = stub_pipeline["make"](count=7, missing=5)
        result = invoke(tmp_path, "--week", "2026-08-10", "--skip-gate")
        assert result.exit_code == 0
        assert (tmp_path / "index.html").exists()

    @pytest.mark.parametrize(
        ("problem", "reason"),
        [
            ("duplicate", "duplicate_links"),
            ("link", "missing_links"),
            ("missing citation", "summary_evidence"),
            ("citation", "summary_evidence"),
            ("excerpt", "summary_evidence"),
            ("quality", "summary_quality"),
        ],
    )
    def test_skip_gate_preserves_html_and_atom_on_integrity_failure(
        self, tmp_path, stub_pipeline, config, problem, reason
    ):
        assert invoke(tmp_path, "--week", "2026-08-03").exit_code == 0
        outputs = [tmp_path / "index.html", tmp_path / "feed.xml"]
        previous = [path.read_bytes() for path in outputs]
        stories = stub_pipeline["make"](count=6)
        story = stories[1]
        config.digest.max_low_quality_summaries = 0
        if problem == "duplicate":
            story.articles = stories[0].articles
            story.summary_evidence = stories[0].summary_evidence
        elif problem == "link":
            story.articles = []
            story.summary = None
        elif problem == "missing citation":
            story.summary_evidence = None
        elif problem == "citation":
            story.summary_evidence.url = "https://example.org/unrelated"
        elif problem == "excerpt":
            story.summary_evidence.excerpt = "A different excerpt from an unrelated article."
        else:
            story.summary = "The weekly reports cover 241 developments in technology and business."
        stub_pipeline["stories"] = stories

        result = invoke(tmp_path, "--week", "2026-08-10", "--skip-gate")

        assert result.exit_code == 1, result.output
        assert "Refusing to publish" in result.output
        assert [path.read_bytes() for path in outputs] == previous
        assert not (tmp_path / "data/archive/2026-08-10.json").exists()
        record = json.loads((tmp_path / "data/runs/2026-08-10.json").read_text())
        assert reason in record["validation_reasons"]

    def test_dry_run_writes_nothing(self, tmp_path, stub_pipeline):
        result = invoke(tmp_path, "--week", "2026-08-10", "--dry-run")
        assert result.exit_code == 0
        assert not (tmp_path / "index.html").exists()
        assert not (tmp_path / "data").exists()
        assert "Story 0" in result.stdout

    def test_rebuilds_the_archive_pages_for_every_edition(self, tmp_path, stub_pipeline):
        invoke(tmp_path, "--week", "2026-08-03")
        invoke(tmp_path, "--week", "2026-08-10")
        assert (tmp_path / "archive" / "2026-08-03.html").exists()
        assert (tmp_path / "archive" / "2026-08-10.html").exists()


class TestRunMetrics:
    def metrics_path(self, tmp_path, week="2026-08-10"):
        return tmp_path / "data" / "runs" / f"{week}.json"

    def test_writes_a_run_record(self, tmp_path, stub_pipeline):
        invoke(tmp_path, "--week", "2026-08-10")
        record = json.loads(self.metrics_path(tmp_path).read_text())
        assert record["week"] == "2026-08-10"
        assert "stage_seconds" in record

    def test_no_metrics_skips_the_record(self, tmp_path, stub_pipeline):
        invoke(tmp_path, "--week", "2026-08-10", "--no-metrics")
        assert not self.metrics_path(tmp_path).exists()
        assert (tmp_path / "index.html").exists()

    def test_dry_run_writes_no_record(self, tmp_path, stub_pipeline):
        invoke(tmp_path, "--week", "2026-08-10", "--dry-run")
        assert not self.metrics_path(tmp_path).exists()

    def test_a_failed_metrics_write_does_not_fail_the_run(
        self, tmp_path, stub_pipeline, monkeypatch
    ):
        """Measurement is never allowed to cost us an edition."""

        def explode(self):
            raise OSError("disk full")

        monkeypatch.setattr(main.metrics.RunMetrics, "to_dict", explode)
        result = invoke(tmp_path, "--week", "2026-08-10")
        assert result.exit_code == 0
        assert (tmp_path / "index.html").exists()
        assert not self.metrics_path(tmp_path).exists()

    def test_records_the_run_even_when_the_gate_rejects_the_digest(self, tmp_path, stub_pipeline):
        """A refused week is exactly the week whose numbers you want to read."""
        stub_pipeline["stories"] = stub_pipeline["make"](count=7, missing=5)
        result = invoke(tmp_path, "--week", "2026-08-10")
        assert result.exit_code != 0
        assert self.metrics_path(tmp_path).exists()


class TestAlreadyPublished:
    """The 2026-08-31 edition was built twice — a manual dispatch, then the
    delayed cron — and the second run silently replaced the first. Rebuilding
    a published week must be an explicit decision."""

    def test_skips_a_week_that_is_already_published(self, tmp_path, stub_pipeline):
        assert invoke(tmp_path, "--week", "2026-08-10").exit_code == 0
        archive = tmp_path / "data" / "archive" / "2026-08-10.json"
        before = archive.read_text()
        stub_pipeline["stories"] = []

        result = invoke(tmp_path, "--week", "2026-08-10")
        assert result.exit_code == 0
        assert "already published" in result.output
        assert archive.read_text() == before

    def test_force_rebuilds_a_published_week(self, tmp_path, stub_pipeline):
        archive = tmp_path / "data" / "archive"
        archive.mkdir(parents=True)
        (archive / "2026-08-10.json").write_text('{"week": "2026-08-10", "stories": []}')

        result = invoke(tmp_path, "--week", "2026-08-10", "--force")
        assert result.exit_code == 0
        assert (tmp_path / "index.html").exists()

    def test_dry_run_still_runs_on_a_published_week(self, tmp_path, stub_pipeline):
        archive = tmp_path / "data" / "archive"
        archive.mkdir(parents=True)
        (archive / "2026-08-10.json").write_text('{"week": "2026-08-10", "stories": []}')

        result = invoke(tmp_path, "--week", "2026-08-10", "--dry-run")
        assert result.exit_code == 0
        assert '"week"' in result.output


@pytest.fixture
def stub_ai_daily(monkeypatch, config):
    """Run the ai-daily CLI against a canned digest instead of the network."""

    def briefs(count=5):
        result = []
        facts = "The AI report describes a new development in the industry."
        for i in range(count):
            title = f"AI story {i}"
            article = make_article(
                title=title,
                url=f"https://publisher{i}.example/ai/{i}",
                source=f"Publisher {i}",
                content=facts,
            )
            result.append(
                AiBrief(
                    title=title,
                    articles=[article],
                    theme="Capabilities",
                    what_happened=facts,
                    why_it_matters="It matters.",
                    watch_next="Watch this.",
                    score=100 - i,
                    what_happened_evidence=tuple(brief_citations(title, article, 600)),
                )
            )
        return result

    state = {"briefs": briefs()}
    monkeypatch.setattr(main, "get_config", lambda path=None: config)
    monkeypatch.setattr(main, "Briefer", lambda settings: object())
    monkeypatch.setattr(
        main.ai_daily,
        "build_ai_daily",
        lambda *a, **k: main.ai_daily.AiDigest(briefs=state["briefs"]),
    )
    state["make"] = briefs
    return state


def invoke_ai_daily(tmp_path, *args):
    return runner.invoke(
        main.app,
        ["ai-daily", "--data-dir", str(tmp_path / "data"), "--site-dir", str(tmp_path), *args],
    )


def publish_draft(tmp_path, draft, digest, *args):
    return runner.invoke(
        main.app,
        [
            "publish-draft",
            str(draft),
            "--sha256",
            digest,
            "--data-dir",
            str(tmp_path / "data"),
            "--site-dir",
            str(tmp_path / "public"),
            *args,
        ],
    )


class TestEditionDraft:
    def test_dec7_weekly_preview_preserves_editorial_content_and_navigation(
        self, tmp_path, stub_pipeline, monkeypatch, config
    ):
        class PreviewDate(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 7, 8, tzinfo=tz)

        monkeypatch.setattr(main, "datetime", PreviewDate)
        previous = "2026-11-30"
        week = "2026-12-07"
        sandbox = tmp_path / "render"
        baseline = tmp_path / "baseline"
        assert invoke(baseline, "--week", previous).exit_code == 0
        # The preview renderer receives an archive copy just like the hosted job.
        previous_edition = baseline / "data" / "archive" / f"{previous}.json"
        archive = sandbox / "data" / "archive"
        archive.mkdir(parents=True)
        (archive / previous_edition.name).write_bytes(previous_edition.read_bytes())

        first, second, *_ = stub_pipeline["stories"]
        headline_url = first.articles[0].url
        first.articles[0].hn_points = 100
        reporting = make_article(url="https://example.org/reporting", content=first.summary)
        analysis = make_article(
            url="https://example.org/analysis",
            content="The pilot published its first independently reviewed results.",
        )
        first.articles.extend([reporting, analysis])
        first.summary_evidence = SummaryEvidence(reporting.url, reporting.content, "fixture")
        [evidence_id] = source_citations(analysis.url, analysis.content)
        reference = EvidenceReference(evidence_id, analysis.url)
        first.why = analysis.content
        first.why_evidence = (reference,)
        second.why = "This uncited note should never appear."
        intro = analysis.content
        digest = Digest(stories=stub_pipeline["stories"], intro=intro, intro_evidence=(reference,))
        monkeypatch.setattr(main.pipeline, "build_digest", lambda *args, **kwargs: digest)

        generator = tmp_path / "generator"
        draft = tmp_path / "validated-edition.json"
        result = invoke(generator, "--week", week, "--prepare-draft", str(draft))
        assert result.exit_code == 0, result.output
        assert not (generator / "index.html").exists()
        assert not (generator / "data" / "archive" / f"{week}.json").exists()

        def no_models(*args, **kwargs):
            pytest.fail("Rendering the approved draft should not need summarization or an editor")

        monkeypatch.setattr(main, "Summarizer", no_models)
        monkeypatch.setattr(main, "Editor", no_models)
        result = publish_draft(
            sandbox,
            draft,
            sha256(draft.read_bytes()).hexdigest(),
            "--product",
            "weekly",
            "--edition-date",
            week,
        )
        assert result.exit_code == 0, result.output

        site = sandbox / "public"
        origin = config.site_url.rstrip("/") + "/"
        permalink = origin + f"archive/{week}.html"
        for relative in ("index.html", f"archive/{week}.html"):
            page = html.parse(site / relative)
            page_url = origin + relative
            assert page.xpath('string(//p[@class="standfirst"])') == intro
            assert page.xpath('//p[@class="intro-sources"]/a/@href') == [analysis.url]
            assert page.xpath('//*[@id="stories"]/li[1]//h2/a/@href') == [headline_url]
            assert page.xpath(
                '//*[@id="stories"]/li[1]//p[@class="story-source-links"]/a/@href'
            ) == [
                reporting.url,
                analysis.url,
            ]
            assert page.xpath('//span[@class="story-case-label"]/text()') == ["Why it matters"]
            assert first.why in page.xpath('string(//p[@class="story-case"])')
            assert second.why not in page.xpath("string(//body)")
            assert [urljoin(page_url, href) for href in page.xpath("//header/nav/a/@href")] == [
                origin,
                origin + "ai/",
            ]
            assert [
                urljoin(page_url, href) for href in page.xpath('//nav//a[@rel="prev"]/@href')
            ] == [
                origin + f"archive/{previous}.html",
            ]
            assert [
                urljoin(page_url, href)
                for href in page.xpath('//link[@type="application/atom+xml"]/@href')
            ] == [
                origin + "feed.xml",
            ]

        feed = ET.parse(site / "feed.xml").getroot()  # noqa: S314 - generated fixture
        [latest, older] = feed.findall("{*}entry")
        assert feed.find("{*}link[@rel='self']").attrib["href"] == origin + "feed.xml"
        assert latest.find("{*}link[@rel='alternate']").attrib["href"] == permalink
        assert older.find("{*}link[@rel='alternate']").attrib["href"] == (
            origin + f"archive/{previous}.html"
        )
        fragment = html.fragment_fromstring(latest.findtext("{*}content"), create_parent="div")
        assert fragment.xpath("string(./p[1])") == intro
        assert fragment.xpath("./p[2]/a/@href") == [analysis.url]
        assert fragment.xpath("./ol/li[1]//a/@href") == [
            headline_url,
            reporting.url,
            analysis.url,
        ]
        assert fragment.xpath(".//strong/text()") == ["Why it matters"]
        assert first.why in fragment.text_content() and second.why not in fragment.text_content()

    @pytest.mark.parametrize(
        ("command", "flag", "stub", "section"),
        [
            (invoke, "--week", "stub_pipeline", ""),
            (invoke_ai_daily, "--date", "stub_ai_daily", "ai"),
        ],
    )
    def test_can_review_then_publish_exact_bytes_in_a_fresh_checkout(
        self, command, flag, stub, section, tmp_path, request, monkeypatch
    ):
        request.getfixturevalue(stub)
        preview = tmp_path / "preview"
        draft = preview / "draft.json"
        date = "2026-08-10"
        result = command(preview, flag, date, "--draft-out", str(draft))
        assert result.exit_code == 0, result.output
        content = draft.read_bytes()
        digest = sha256(content).hexdigest()
        assert digest in result.output
        assert set(preview.iterdir()) == {draft}
        assert json.loads(content)["validation"] == "passed"

        def unused(*args, **kwargs):
            pytest.fail("Publishing the saved draft must not run a model")

        monkeypatch.setattr(main, "Summarizer", unused)
        monkeypatch.setattr(main, "Editor", unused)
        monkeypatch.setattr(main, "Briefer", unused)

        destination = tmp_path / "fresh"
        with draft.open("ab") as tampered:
            tampered.write(b" ")
        result = publish_draft(destination, draft, digest)
        assert result.exit_code == 2
        assert "does not match" in result.output
        assert not destination.exists()

        draft.write_bytes(content)
        result = publish_draft(destination, draft, digest)
        assert result.exit_code == 0, result.output
        assert (destination / "public" / section / "index.html").exists()
        archive = destination / "data" / section / "archive" / f"{date}.json"
        assert json.loads(archive.read_bytes()) == json.loads(content)["edition"]
        retry = publish_draft(destination, draft, digest)
        assert retry.exit_code == 0 and "already published" in retry.output

    def test_saves_the_hosted_draft_before_rendering(self, tmp_path, stub_pipeline, monkeypatch):
        draft = tmp_path / "artifact.json"
        monkeypatch.setenv("LWIT_DRAFT_ARTIFACT", str(draft))

        def broken_render(*args, **kwargs):
            raise OSError("render interrupted")

        monkeypatch.setattr(main.pipeline, "generate_site", broken_render)
        result = invoke(tmp_path, "--week", "2026-08-10")
        assert result.exit_code != 0
        assert json.loads(draft.read_bytes())["edition"]["week"] == "2026-08-10"

    def test_gate_override_does_not_save_a_validated_draft(
        self, tmp_path, stub_pipeline, monkeypatch
    ):
        stub_pipeline["stories"] = stub_pipeline["make"](missing=5)
        draft = tmp_path / "artifact.json"
        monkeypatch.setenv("LWIT_DRAFT_ARTIFACT", str(draft))
        result = invoke(tmp_path, "--week", "2026-08-10", "--skip-gate")
        assert result.exit_code == 0
        assert not draft.exists()

    @pytest.mark.parametrize(
        ("command", "flag", "stub", "product", "section"),
        [
            (invoke, "--week", "stub_pipeline", "weekly", ""),
            (invoke_ai_daily, "--date", "stub_ai_daily", "ai_daily", "ai"),
        ],
    )
    def test_prepare_then_publish_on_separate_runners(
        self, command, flag, stub, product, section, tmp_path, request, monkeypatch
    ):
        request.getfixturevalue(stub)
        generation = tmp_path / "generation"
        draft = tmp_path / "validated-edition.json"
        attempt = tmp_path / "publication-attempt.json"
        monkeypatch.setenv("LWIT_ATTEMPT_RECORD", str(attempt))
        label = "2026-08-10"
        result = command(generation, flag, label, "--prepare-draft", str(draft))
        assert result.exit_code == 0, result.output
        assert not (generation / section / "index.html").exists()
        assert not (generation / "data" / section / "archive").exists()
        assert not (generation / "data" / section / "runs").exists()
        payload = draft.read_bytes()
        envelope = json.loads(payload)
        record = json.loads(attempt.read_bytes())
        assert envelope["validation"] == "passed"
        assert envelope["generation_record"] == record
        assert record["status"] == "prepared"
        assert "consensus_missed" not in record and "summary_models" not in record

        def unused(*args, **kwargs):
            pytest.fail("A publishing job should never run a model or fetch candidates")

        for name in ("Summarizer", "Editor", "Briefer"):
            monkeypatch.setattr(main, name, unused)
        monkeypatch.setattr(main.pipeline, "build_digest", unused)
        monkeypatch.setattr(main.ai_daily, "build_ai_daily", unused)
        for variable in ("OPENROUTER_API_KEY", "PERPLEXITY_API_KEY", "HF_TOKEN"):
            monkeypatch.delenv(variable, raising=False)

        destination = tmp_path / "publisher"
        checksum = sha256(payload).hexdigest()
        wrong_product = "ai_daily" if product == "weekly" else "weekly"
        rejected = publish_draft(destination, draft, checksum, "--product", wrong_product)
        assert rejected.exit_code == 2 and "different product" in rejected.output
        rejected = publish_draft(destination, draft, checksum, "--edition-date", "2026-08-11")
        assert rejected.exit_code == 2 and "different edition date" in rejected.output
        assert not destination.exists()

        published = publish_draft(
            destination, draft, checksum, "--product", product, "--edition-date", label
        )
        assert published.exit_code == 0, published.output
        data = destination / "data" / section
        assert json.loads((data / "archive" / f"{label}.json").read_bytes()) == envelope["edition"]
        assert json.loads((data / "runs" / f"{label}.json").read_bytes()) == record | {
            "status": "published"
        }
        assert (destination / "public" / section / "index.html").is_file()
        retry = publish_draft(destination, draft, checksum, "--force")
        assert retry.exit_code == 0 and "already published" in retry.output

    def test_prepared_weekly_override_requires_approval_from_the_writer(
        self, tmp_path, stub_pipeline
    ):
        stub_pipeline["stories"] = stub_pipeline["make"](count=6, missing=4)
        generation = tmp_path / "generation"
        draft = tmp_path / "incomplete.json"
        args = ("--week", "2026-08-10", "--skip-gate", "--prepare-draft", str(draft))
        prepared = invoke(generation, *args)
        assert prepared.exit_code == 0, prepared.output
        payload = draft.read_bytes()
        envelope = json.loads(payload)
        assert envelope["validation"] == "completeness_override"
        assert set(envelope["validation_exceptions"]) == {"story_count", "missing_summaries"}

        destination = tmp_path / "publisher"
        checksum = sha256(payload).hexdigest()
        rejected = publish_draft(destination, draft, checksum)
        assert rejected.exit_code == 2 and "requires --skip-gate" in rejected.output
        assert not destination.exists()
        assert publish_draft(destination, draft, checksum, "--skip-gate").exit_code == 0

        invalid = tmp_path / "invalid.json"
        invalid.write_text(json.dumps(envelope | {"validation_exceptions": ["duplicate_links"]}))
        rejected = publish_draft(
            tmp_path / "other", invalid, sha256(invalid.read_bytes()).hexdigest(), "--skip-gate"
        )
        assert rejected.exit_code == 2 and "invalid validation result" in rejected.output

        draft.unlink()
        stub_pipeline["stories"][0].articles = []
        rejected = invoke(generation, *args)
        assert rejected.exit_code == 1
        assert not draft.exists()

    def test_prepare_skips_a_published_edition_and_can_handoff_an_archive_repair(
        self, tmp_path, stub_pipeline, monkeypatch
    ):
        label = "2026-08-10"
        assert invoke(tmp_path, "--week", label).exit_code == 0
        draft = tmp_path / "repair.json"
        archive = tmp_path / "data" / "archive" / f"{label}.json"
        saved = archive.read_bytes()

        def unused(*args, **kwargs):
            pytest.fail("Skipping or repairing an archived edition should reuse its data")

        monkeypatch.setattr(main, "Summarizer", unused)
        monkeypatch.setattr(main.pipeline, "generate_site", unused)
        args = ("--week", label, "--prepare-draft", str(draft))
        assert invoke(tmp_path, *args).exit_code == 0
        assert not draft.exists()
        (tmp_path / "index.html").unlink()
        prepared = invoke(tmp_path, *args)
        assert prepared.exit_code == 0, prepared.output
        assert json.loads(draft.read_bytes())["edition"] == json.loads(saved)
        assert "generation_record" not in json.loads(draft.read_bytes())
        assert not (tmp_path / "index.html").exists()


class TestAiDailyCommand:
    def test_publishes_a_good_briefing(self, tmp_path, stub_ai_daily):
        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15")
        assert result.exit_code == 0
        assert (tmp_path / "ai" / "index.html").exists()
        archive = tmp_path / "data" / "ai" / "archive" / "2026-09-15.json"
        edition = json.loads(archive.read_text())
        [reference] = edition["stories"][0]["what_happened_evidence"]
        assert reference == stub_ai_daily["briefs"][0].what_happened_evidence[0]

    def test_keeps_html_and_atom_live_when_a_cited_fact_fails_validation(
        self, tmp_path, stub_ai_daily
    ):
        assert invoke_ai_daily(tmp_path, "--date", "2026-09-14").exit_code == 0
        outputs = [tmp_path / "ai" / name for name in ("index.html", "feed.xml")]
        previous = [output.read_bytes() for output in outputs]
        stub_ai_daily["briefs"][
            0
        ].what_happened = "The AI report denies a new development in the industry."

        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15")

        assert result.exit_code == 1
        assert "unsupported by its cited evidence" in result.output
        assert [output.read_bytes() for output in outputs] == previous
        assert not (tmp_path / "data" / "ai" / "archive" / "2026-09-15.json").exists()

    def test_fails_when_no_model_produced_a_verdict(self, tmp_path, stub_ai_daily):
        stub_ai_daily["briefs"] = []
        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15")
        assert result.exit_code != 0
        assert not (tmp_path / "ai" / "index.html").exists()

    def test_refuses_a_briefing_below_the_configured_floor(self, tmp_path, stub_ai_daily):
        stub_ai_daily["briefs"] = stub_ai_daily["make"](count=1)
        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15")
        assert result.exit_code == 1
        assert "expected 4 to 5 stories, got 1" in result.output
        assert not (tmp_path / "data" / "ai" / "latest.json").exists()

    def test_refuses_duplicate_links_at_the_publish_boundary(self, tmp_path, stub_ai_daily):
        first, second, *_ = stub_ai_daily["briefs"]
        second.articles[0].url = first.articles[0].url + "?utm_medium=test"
        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15")
        assert result.exit_code == 1
        assert "repeats an article link" in result.output
        assert not (tmp_path / "ai" / "index.html").exists()

    def test_dry_run_writes_nothing(self, tmp_path, stub_ai_daily):
        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15", "--dry-run")
        assert result.exit_code == 0
        assert not (tmp_path / "ai").exists()
        assert not (tmp_path / "data").exists()
        assert "AI story 0" in result.stdout

    def test_skips_a_day_that_is_already_published(self, tmp_path, stub_ai_daily):
        assert invoke_ai_daily(tmp_path, "--date", "2026-09-15").exit_code == 0
        archive = tmp_path / "data" / "ai" / "archive" / "2026-09-15.json"
        before = archive.read_text()
        stub_ai_daily["briefs"] = []

        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15")
        assert result.exit_code == 0
        assert "already published" in result.output
        assert archive.read_text() == before

    def test_force_rebuilds_a_published_day(self, tmp_path, stub_ai_daily):
        archive = tmp_path / "data" / "ai" / "archive"
        archive.mkdir(parents=True)
        (archive / "2026-09-15.json").write_text('{"date": "2026-09-15", "stories": []}')

        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15", "--force")
        assert result.exit_code == 0
        assert (tmp_path / "ai" / "index.html").exists()

    def test_disabled_in_config_does_nothing(self, tmp_path, stub_ai_daily, config):
        config.ai_daily.enabled = False
        result = invoke_ai_daily(tmp_path, "--date", "2026-09-15")
        assert result.exit_code == 0
        assert "disabled" in result.output
        assert not (tmp_path / "ai").exists()


@pytest.fixture(params=["week", "date"])
def publisher(request, tmp_path):
    if request.param == "week":
        request.getfixturevalue("stub_pipeline")
        return (
            invoke,
            "--week",
            main.pipeline,
            "build_digest",
            "generate_site",
            tmp_path / "data",
            tmp_path,
        )
    request.getfixturevalue("stub_ai_daily")
    return (
        invoke_ai_daily,
        "--date",
        main.ai_daily,
        "build_ai_daily",
        "generate_ai_site",
        tmp_path / "data" / "ai",
        tmp_path / "ai",
    )


class TestPublicationRecovery:
    def test_publish_keeps_unchanged_dated_pages_and_assets_in_place(self, tmp_path, publisher):
        command, option, _, _, _, _, site_dir = publisher
        for label in ("2026-09-13", "2026-09-14"):
            assert command(tmp_path, option, label).exit_code == 0
        unchanged = [site_dir / "archive/2026-09-13.html", site_dir / "style.css"]
        originals = [(path.stat().st_ino, path.read_bytes()) for path in unchanged]

        result = command(tmp_path, option, "2026-09-15")

        assert result.exit_code == 0, result.exception
        assert [(path.stat().st_ino, path.read_bytes()) for path in unchanged] == originals
        assert "2026-09-15.html" in (site_dir / "archive/2026-09-14.html").read_text()

    def test_historical_rebuild_uses_the_edition_window_and_keeps_newer_output(
        self, tmp_path, monkeypatch, publisher
    ):
        command, option, module, build_name, _, data_dir, site_dir = publisher
        for label in ("2026-09-13", "2026-09-14", "2026-09-15"):
            assert command(tmp_path, option, label).exit_code == 0
        newest = (data_dir / "latest.json").read_bytes()
        build = getattr(module, build_name)
        field = option.removeprefix("--")

        def verify_build(*args, **kwargs):
            assert kwargs["now"] == datetime.combine(date(2026, 9, 14), time.max, tzinfo=UTC)
            assert [edition[field] for edition in kwargs["editions"]] == ["2026-09-13"]
            return build(*args, **kwargs)

        monkeypatch.setattr(module, build_name, verify_build)
        result = command(tmp_path, option, "2026-09-14", "--force")
        assert result.exit_code == 0, result.exception
        assert (data_dir / "latest.json").read_bytes() == newest
        rebuilt = json.loads((data_dir / "archive" / "2026-09-14.json").read_text())
        assert datetime.fromisoformat(rebuilt["generated_at"]).date() > date(2026, 9, 14)
        assert "2026-09-15" in (site_dir / "index.html").read_text()

    def test_unexpected_failure_produces_a_sanitized_attempt_record(
        self, tmp_path, monkeypatch, publisher
    ):
        command, option, module, build_name, _, data_dir, _ = publisher
        artifact = tmp_path / "attempt.json"
        monkeypatch.setenv("LWIT_ATTEMPT_RECORD", str(artifact))

        def fail_build(*args, **kwargs):
            record = kwargs["metrics"]
            record.consensus_missed = ["Nonpublic diagnostic sample"]
            with record.stage("fetch"):
                raise RuntimeError("Raw diagnostic detail")

        monkeypatch.setattr(module, build_name, fail_build)
        assert command(tmp_path, option, "2026-09-14").exit_code == 1
        first = json.loads(artifact.read_text())
        assert first["status"] == "failed"
        assert first["error_type"] == "RuntimeError"
        assert "fetch" in first["stage_seconds"]
        assert "Raw diagnostic" not in artifact.read_text()
        assert "consensus_missed" not in first
        assert command(tmp_path, option, "2026-09-14").exit_code == 1
        second = json.loads(artifact.read_text())
        assert first["attempt_id"] != second["attempt_id"]
        assert len(list((data_dir / ".publication" / "attempts").glob("*.json"))) == 2

    def test_pending_forced_rebuild_takes_precedence_over_an_existing_archive(
        self, tmp_path, monkeypatch, publisher
    ):
        command, option, module, build_name, render_name, data_dir, site_dir = publisher
        edition = "2026-09-15"
        assert command(tmp_path, option, edition).exit_code == 0
        archive = data_dir / "archive" / f"{edition}.json"
        original = archive.read_bytes()

        def fail_render(*args, **kwargs):
            raise OSError("interrupted rebuild")

        with monkeypatch.context() as patch:
            patch.setattr(module, render_name, fail_render)
            assert command(tmp_path, option, edition, "--force").exit_code == 1
        assert archive.read_bytes() == original

        monkeypatch.setattr(module, build_name, lambda *a, **k: pytest.fail("Unexpected model run"))
        result = command(tmp_path, option, edition)
        assert result.exit_code == 0, result.exception
        assert "Recovered publication" in result.output
        assert (site_dir / "index.html").exists()

    @pytest.mark.parametrize("failure", ["render", "feed.xml", "latest.json", "2026-09-15.json"])
    def test_recovers_without_rerunning_models(self, tmp_path, monkeypatch, publisher, failure):
        command, option, module, build_name, render_name, data_dir, site_dir = publisher
        previous = "2026-09-14"
        edition = "2026-09-15"
        target_archive = data_dir / "archive" / f"{edition}.json"
        previous_run = command(tmp_path, option, previous)
        assert previous_run.exit_code == 0, previous_run.exception
        previous_home = (site_dir / "index.html").read_bytes()
        previous_latest = (data_dir / "latest.json").read_bytes()

        with monkeypatch.context() as patch:
            if failure == "render":

                def fail_render(editions, output_dir, **kwargs):
                    (output_dir / "index.html").write_text("Partial render")
                    raise OSError("interrupted render")

                patch.setattr(module, render_name, fail_render)
            else:
                replace = Path.replace
                target = site_dir / failure if failure == "feed.xml" else data_dir / failure
                if failure == target_archive.name:
                    target = target_archive

                def fail_replace(path, destination):
                    if destination == target:
                        raise OSError("interrupted publication")
                    return replace(path, destination)

                patch.setattr(Path, "replace", fail_replace)
            assert command(tmp_path, option, edition).exit_code == 1

        assert not target_archive.exists()
        if failure == "render":
            assert (site_dir / "index.html").read_bytes() == previous_home
            assert (data_dir / "latest.json").read_bytes() == previous_latest

        def no_model(*args, **kwargs):
            pytest.fail("Recovery should reuse the staged edition")

        monkeypatch.setattr(module, build_name, no_model)
        result = command(tmp_path, option, edition)
        assert result.exit_code == 0, result.exception
        assert "Recovered publication" in result.output
        assert target_archive.read_bytes() == (data_dir / "latest.json").read_bytes()
        assert (site_dir / "archive" / f"{edition}.html").is_file()
        assert edition in (site_dir / "feed.xml").read_text()
        assert "already published" in command(tmp_path, option, edition).output

    @pytest.mark.parametrize("missing", ["feed.xml", "archive.js", "archive/index.html"])
    def test_repairs_legacy_archive_when_static_files_are_missing(
        self, tmp_path, monkeypatch, publisher, missing
    ):
        command, option, module, build_name, _, data_dir, site_dir = publisher
        edition = "2026-09-15"
        assert command(tmp_path, option, edition).exit_code == 0
        old_archive = (data_dir / "archive" / f"{edition}.json").read_bytes()
        (site_dir / missing).unlink()
        monkeypatch.setattr(module, build_name, lambda *a, **k: pytest.fail("Unexpected model run"))
        result = command(tmp_path, option, edition)
        assert result.exit_code == 0, result.exception
        assert "Recovered publication" in result.output
        assert (data_dir / "archive" / f"{edition}.json").read_bytes() == old_archive
        assert (site_dir / missing).exists()

    def test_invalid_dates_do_not_create_output(self, tmp_path, publisher):
        command, option, *_ = publisher
        result = command(tmp_path, option, "2026-02-30")
        assert result.exit_code == 2
        assert "calendar date in YYYY-MM-DD format" in result.output
        assert not (tmp_path / "data").exists()

    def test_repairs_truncated_latest_json_from_the_archive(self, tmp_path, monkeypatch, publisher):
        command, option, module, build_name, _, data_dir, _ = publisher
        edition = "2026-09-15"
        assert command(tmp_path, option, edition).exit_code == 0
        latest = data_dir / "latest.json"
        latest.write_text("{")
        monkeypatch.setattr(module, build_name, lambda *a, **k: pytest.fail("Unexpected model run"))

        result = command(tmp_path, option, edition)
        assert result.exit_code == 0, result.exception
        assert "Recovered publication" in result.output
        assert latest.read_bytes() == (data_dir / "archive" / f"{edition}.json").read_bytes()
