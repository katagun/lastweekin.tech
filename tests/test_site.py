"""Tests for static site generation."""

import json
import re
import shutil
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pytest
from conftest import NOW, make_article, make_story
from jinja2 import Environment, FileSystemLoader, Template
from lxml import html
from test_ai_daily import ai_edition

from lastweekintech import ai_daily, pipeline

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "src" / "lastweekintech" / "templates"
STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "lastweekintech" / "static"


def edition(
    week="2026-08-10",
    title="Anthropic ships something",
    summary="A real summary here.",
    category="AI",
    articles=None,
):
    story = make_story(
        title=title,
        category=category,
        articles=articles or [make_article(source="WIRED")],
    )
    story.summary = summary
    return pipeline.build_edition([story], week=week, now=NOW)


def generate(tmp_path, editions):
    return pipeline.generate_site(
        editions,
        output_dir=tmp_path,
        template_dir=TEMPLATE_DIR,
        static_dir=STATIC_DIR,
    )


def render(**context):
    """Render the template directly, to exercise variables the pipeline does not pass yet."""
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    defaults = {
        "edition": edition(),
        "root": "",
        "is_latest": True,
        "page_title": "LastWeekIn.Tech",
        "description": "The week in tech.",
    }
    return env.get_template("edition.html.jinja").render({**defaults, **context})


class TestGenerateSite:
    def test_historical_non_web_urls_render_as_plain_headlines(self, tmp_path):
        archived = edition()
        archived["stories"][0]["url"] = "mailto:desk@example.com"
        generate(tmp_path, [archived])
        page = (tmp_path / "index.html").read_text()
        assert "Anthropic ships something" in page
        assert 'href="mailto:' not in page

    def test_writes_the_latest_edition_to_the_index(self, tmp_path):
        generate(tmp_path, [edition()])
        assert "Anthropic ships something" in (tmp_path / "index.html").read_text()

    def test_legacy_edition_does_not_infer_a_summary_source_from_the_headline(self, tmp_path):
        archived = edition()
        del archived["stories"][0]["summary_source_url"]
        generate(tmp_path, [archived])
        page = (tmp_path / "index.html").read_text()
        assert "A real summary here." in page
        assert "Read the source" not in page
        assert "Read the source" not in (tmp_path / "feed.xml").read_text()

    def test_writes_a_page_per_archived_edition(self, tmp_path):
        generate(tmp_path, [edition(week="2026-08-10"), edition(week="2026-08-03")])
        assert (tmp_path / "archive" / "2026-08-03.html").exists()
        assert (tmp_path / "archive" / "2026-08-10.html").exists()

    def test_index_links_to_past_editions(self, tmp_path):
        generate(tmp_path, [edition(week="2026-08-10"), edition(week="2026-08-03")])
        assert "archive/2026-08-03.html" in (tmp_path / "index.html").read_text()

    def test_archive_pages_link_back_to_the_stylesheet_and_home(self, tmp_path):
        generate(tmp_path, [edition(week="2026-08-10"), edition(week="2026-08-03")])
        page = (tmp_path / "archive" / "2026-08-03.html").read_text()
        assert "../style.css" in page
        assert 'href="../index.html"' in page

    def test_copies_the_stylesheet(self, tmp_path):
        generate(tmp_path, [edition()])
        assert (tmp_path / "style.css").read_text() == (STATIC_DIR / "style.css").read_text()

    def test_external_links_do_not_leak_the_opener(self, tmp_path):
        generate(tmp_path, [edition()])
        index = (tmp_path / "index.html").read_text()
        assert index.count('target="_blank"') == index.count('rel="noopener noreferrer"')

    def test_describes_the_page_for_search_engines_and_social_cards(self, tmp_path):
        generate(tmp_path, [edition()])
        index = (tmp_path / "index.html").read_text()
        assert '<meta name="description"' in index
        assert '<meta property="og:title"' in index

    def test_escapes_markup_in_story_titles(self, tmp_path):
        generate(tmp_path, [edition(title="<script>alert(1)</script>")])
        assert "<script>alert(1)</script>" not in (tmp_path / "index.html").read_text()

    def test_omits_the_summary_block_when_there_is_none(self, tmp_path):
        generate(tmp_path, [edition(summary="")])
        assert "story-summary" not in (tmp_path / "index.html").read_text()

    @pytest.mark.parametrize("separator", [" ", "\n\n"])
    def test_summary_paragraphs_keep_the_original_text_in_html_and_atom(self, tmp_path, separator):
        first = "The U.S. agency reported “progress” on its long-running investigation. " * 4
        second = "The results include <observations> from a separate team of researchers. " * 4
        paragraphs = [first.strip(), second.strip()]
        generate(tmp_path, [edition(summary=separator.join(paragraphs))])
        page = html.parse(tmp_path / "index.html")
        assert page.xpath('//p[@class="story-summary"]/text()') == paragraphs
        feed = html.fromstring((tmp_path / "feed.xml").read_bytes())
        fragment = html.fragment_fromstring(feed.xpath("string(//content)"), create_parent=True)
        assert fragment.xpath("//li/p/text()")[-2:] == paragraphs

    def test_returns_every_page_it_wrote(self, tmp_path):
        pages = generate(tmp_path, [edition(week="2026-08-10"), edition(week="2026-08-03")])
        assert {p for p in pages if p.suffix == ".html"} == {
            tmp_path / "index.html",
            tmp_path / "archive" / "index.html",
            tmp_path / "archive" / "2026-08-10.html",
            tmp_path / "archive" / "2026-08-03.html",
        }

    def test_does_nothing_without_editions(self, tmp_path):
        assert generate(tmp_path, []) == []
        assert not (tmp_path / "index.html").exists()


def multi_outlet_story(sources=("WIRED", "Ars Technica", "The Verge"), hn_points=None):
    return [
        make_article(source=source, url=f"https://example.com/{source}", hn_points=hn_points)
        for source in sources
    ]


class TestWhyItMadeTheCut:
    """Selection is the product; the evidence for it belongs on the page."""

    def test_reports_hacker_news_traction(self, tmp_path):
        generate(tmp_path, [edition(articles=[make_article(source="WIRED", hn_points=512)])])
        assert "512 points on Hacker News" in (tmp_path / "index.html").read_text()

    def test_inline_coverage_links_each_outlet_once_and_keeps_the_kicker_clean(self, tmp_path):
        articles = [
            make_article(source="WIRED", url="https://wired.com/news"),
            make_article(source="The Verge", url="https://theverge.com/news"),
        ]
        issue = edition(articles=articles)
        story = issue["stories"][0]
        story["summary_source_url"] = articles[0].url
        story["why_evidence"] = [{"url": articles[0].url}]
        generate(tmp_path, [issue])
        page = html.parse(tmp_path / "index.html")
        assert "WIRED" not in page.xpath('string(//p[@class="story-meta"])')
        assert page.xpath('//p[@class="story-source-links"]/a/text()') == ["WIRED", "The Verge"]
        assert not page.xpath("//details")
        assert set(page.xpath('//p[@class="story-source-links"]/a/@href')) == {
            a.url for a in articles
        }

    def test_legacy_or_unsafe_coverage_is_listed_without_making_up_links(self, tmp_path):
        issue = edition(articles=multi_outlet_story())
        story = issue["stories"][0]
        story["source_urls"] = {"Ars Technica": "javascript:alert(1)"}
        generate(tmp_path, [issue])
        page = html.parse(tmp_path / "index.html")
        assert "Ars Technica" in page.xpath('string(//p[@class="story-source-links"])')
        assert not page.xpath("//details")
        assert "The Verge" in page.xpath('string(//p[@class="story-source-links"])')
        assert page.xpath('//p[@class="story-source-links"]/a/@href') == [story["url"]]

    def test_reports_breadth_of_coverage(self, tmp_path):
        generate(tmp_path, [edition(articles=multi_outlet_story())])
        assert "covered by 3 outlets" in (tmp_path / "index.html").read_text().lower()

    def test_reports_both_signals_together(self, tmp_path):
        generate(tmp_path, [edition(articles=multi_outlet_story(hn_points=512))])
        index = (tmp_path / "index.html").read_text()
        assert "512 points on Hacker News" in index
        assert "covered by 3 outlets" in index.lower()

    def test_says_nothing_rather_than_none_when_there_is_no_evidence(self, tmp_path):
        archived = {
            "week": "2026-01-05",
            "generated_at": "2026-01-05T09:00:00Z",
            "stories": [
                {
                    "rank": 1,
                    "title": "A lone report",
                    "source": "Ars Technica",
                    "sources": ["Ars Technica"],
                    "source_count": 1,
                    "url": "https://example.com/a",
                    "category": "General Tech",
                    "hn_points": None,
                    "score": None,
                    "summary": "",
                }
            ],
        }
        generate(tmp_path, [archived])
        index = (tmp_path / "index.html").read_text()
        assert "None" not in index
        assert "points on Hacker News" not in index
        assert "outlets" not in index

    def test_never_prints_the_raw_score(self, tmp_path):
        story = make_story(title="Scored story", articles=[make_article(source="WIRED")])
        story.summary = "A summary."
        story.score = 4.321
        generate(tmp_path, [pipeline.build_edition([story], week="2026-08-10", now=NOW)])
        assert "4.321" not in (tmp_path / "index.html").read_text()


class TestCategoryChips:
    def test_gives_a_known_category_its_own_class(self, tmp_path):
        generate(tmp_path, [edition(category="Security")])
        assert "category-security" in (tmp_path / "index.html").read_text()

    def test_falls_back_to_a_neutral_chip_for_an_unknown_category(self, tmp_path):
        generate(tmp_path, [edition(category="Quantum")])
        index = (tmp_path / "index.html").read_text()
        assert "Quantum" in index
        assert "category-ai" not in index

    def test_handles_a_multiword_category(self, tmp_path):
        generate(tmp_path, [edition(category="Open Source")])
        index = (tmp_path / "index.html").read_text()
        assert "category-open-source" in index
        assert "Open Source" in index

    def test_escapes_markup_in_a_category(self, tmp_path):
        generate(tmp_path, [edition(category="<script>alert(1)</script>")])
        assert "<script>alert(1)</script>" not in (tmp_path / "index.html").read_text()


class TestDiscoveryMetadata:
    def test_advertises_the_feed_for_autodiscovery(self, tmp_path):
        generate(tmp_path, [edition()])
        index = (tmp_path / "index.html").read_text()
        assert 'rel="alternate"' in index
        assert 'type="application/atom+xml"' in index
        assert "feed.xml" in index

    def test_archive_pages_point_at_the_feed_at_the_site_root(self, tmp_path):
        generate(tmp_path, [edition(week="2026-08-10"), edition(week="2026-08-03")])
        page = (tmp_path / "archive" / "2026-08-03.html").read_text()
        assert "../feed.xml" in page

    def test_asks_for_a_large_social_card(self, tmp_path):
        generate(tmp_path, [edition()])
        assert 'content="summary_large_image"' in (tmp_path / "index.html").read_text()

    def test_omits_absolute_metadata_when_no_site_url_is_configured(self):
        """The pipeline passes site_url today, but the template must not depend on it."""
        page = render()
        assert 'rel="canonical"' not in page
        assert 'property="og:image"' not in page
        assert "feed.xml" in page

    def test_pipeline_pages_carry_the_configured_site_url(self, tmp_path):
        generate(tmp_path, [edition()])
        index = (tmp_path / "index.html").read_text()
        assert 'rel="canonical"' in index
        assert "og.png" in index

    def test_uses_the_site_url_for_the_card_image_and_canonical(self):
        page = render(site_url="https://lastweekin.tech")
        assert '<meta property="og:image" content="https://lastweekin.tech/og.png"' in page
        assert '<link rel="canonical" href="https://lastweekin.tech/"' in page

    def test_tolerates_a_trailing_slash_on_the_site_url(self):
        page = render(site_url="https://lastweekin.tech/")
        assert "https://lastweekin.tech//" not in page

    def test_canonicalises_an_archive_page_to_its_own_url(self):
        page = render(
            site_url="https://lastweekin.tech",
            edition=edition(week="2026-08-03"),
            root="../",
            is_latest=False,
        )
        assert (
            '<link rel="canonical" href="https://lastweekin.tech/archive/2026-08-03.html"' in page
        )


class TestReaderPolish:
    def test_has_exactly_one_top_level_heading(self, tmp_path):
        generate(tmp_path, [edition()])
        assert (tmp_path / "index.html").read_text().count("<h1") == 1

    def test_announces_the_rank_to_screen_readers(self, tmp_path):
        """The big numeral is decorative; the rank itself must still be read
        aloud, from the visually-hidden text ahead of the story meta."""
        generate(tmp_path, [edition()])
        index = (tmp_path / "index.html").read_text()
        assert "Number 1." in index

    def test_does_not_call_out_to_a_third_party_font_host(self, tmp_path):
        generate(tmp_path, [edition()])
        index = (tmp_path / "index.html").read_text()
        assert "fonts.googleapis.com" not in index
        assert "fonts.gstatic.com" not in index

    def test_writes_dates_the_way_a_reader_says_them(self, tmp_path):
        generate(tmp_path, [edition(week="2026-08-10")])
        index = (tmp_path / "index.html").read_text()
        assert '<time datetime="2026-08-10">Aug 10, 2026</time>' in index

    def test_falls_back_to_the_raw_week_for_an_unexpected_date(self):
        assert "whenever" in render(edition=edition(week="whenever"))


@pytest.fixture(params=["weekly", "daily"])
def archive_site(request):
    if request.param == "weekly":
        return edition, pipeline.generate_site, Path("."), "week"
    return ai_edition, ai_daily.generate_ai_site, Path("ai"), "date"


def test_archive_index_groups_years_and_dated_pages_link_to_neighbors(tmp_path):
    labels = ["2025-12-30", "2026-01-01", "2026-01-02", "2026-01-03"]
    generate(tmp_path, [edition(label) for label in labels])
    ai_daily.generate_ai_site([ai_edition(label) for label in labels], tmp_path)

    for section in (tmp_path, tmp_path / "ai"):
        archive = section / "archive"
        index = (archive / "index.html").read_text()
        assert index.index(">2026<") < index.index(">2025<")
        assert re.findall(r'href="(\d{4}-\d{2}-\d{2})\.html"', index) == labels[::-1]
        assert 'href="archive/index.html"' in (section / "index.html").read_text()
        for position, label in enumerate(labels):
            page = (archive / f"{label}.html").read_text()
            assert 'href="../archive/index.html"' in page
            links = re.findall(r'href="\.\./archive/(\d{4}-\d{2}-\d{2})\.html"([^>]*)>', page)
            expected = []
            if position > 0:
                expected.append((labels[position - 1], ' rel="prev"'))
            if position + 1 < len(labels):
                expected.append((labels[position + 1], ' rel="next"'))
            assert links == expected

    for page in tmp_path.rglob("*.html"):
        for href in re.findall(r'href="([^"]+)"', page.read_text()):
            url = urlsplit(href)
            if not url.scheme and not url.netloc and url.path:
                target = (
                    tmp_path / url.path.lstrip("/")
                    if url.path.startswith("/")
                    else page.parent / url.path
                )
                assert target.is_file() or (target / "index.html").is_file(), (page, href)


@pytest.mark.parametrize(
    ("added", "rerendered"),
    [
        ("2026-01-05", ["2026-01-05", "2026-01-04"]),
        ("2026-01-03", ["2026-01-04", "2026-01-03", "2026-01-02"]),
    ],
)
def test_incremental_build_matches_clean_render(
    tmp_path, monkeypatch, archive_site, added, rerendered
):
    make_edition, build, section, date_field = archive_site
    editions = [make_edition(label) for label in ("2026-01-04", "2026-01-02", "2026-01-01")]
    previous = tmp_path / "previous"
    build(editions, previous)
    entries = [*editions, make_edition(added)]
    rendered = []
    render = Template.render

    def track(template, *args, **context):
        if "edition" in context and not context["is_latest"]:
            rendered.append(context["edition"][date_field])
        return render(template, *args, **context)

    stage = tmp_path / "incremental"
    with monkeypatch.context() as patch:
        patch.setattr(Template, "render", track)
        build(entries, stage, previous_output_dir=previous)
    assert rendered == rerendered
    clean = tmp_path / "clean"
    build(entries, clean)
    files = {path.relative_to(stage) for path in stage.rglob("*") if path.is_file()}
    assert files == {path.relative_to(clean) for path in clean.rglob("*") if path.is_file()}
    assert all((stage / path).read_bytes() == (clean / path).read_bytes() for path in files)
    for unchanged in (section / "archive/2026-01-01.html", section / "style.css"):
        assert (stage / unchanged).samefile(previous / unchanged)


def test_homepage_restores_recent_dates_with_a_bounded_list(tmp_path, archive_site):
    make_edition, build, section, _ = archive_site
    dates = [f"2026-01-{day:02}" for day in range(1, 11)]
    build([make_edition(label) for label in dates], tmp_path)
    home = (tmp_path / section / "index.html").read_text()
    dated = (tmp_path / section / "archive/2026-01-09.html").read_text()
    assert re.findall(r'href="archive/(2026-01-\d\d)\.html"', home) == dates[-2:-9:-1]
    assert "Browse all editions" in home
    assert 'class="recent-editions"' not in dated


def test_masthead_links_to_both_latest_editions_from_home_and_archive(tmp_path, archive_site):
    make_edition, build, section, _ = archive_site
    build([make_edition("2026-12-04")], tmp_path)
    section_url = "https://example.test/" if section == Path(".") else "https://example.test/ai/"
    for path, current in (
        ("index.html", "page"),
        ("archive/2026-12-04.html", "location"),
        ("archive/index.html", "location"),
    ):
        page = (tmp_path / section / path).read_text()
        nav = re.search(r'<nav class="section-navigation"[^>]*>(.*?)</nav>', page, re.DOTALL)
        assert nav is not None
        links = re.findall(r'<a class="section-link" href="([^"]+)"([^>]*)>([^<]+)</a>', nav[1])
        assert [(urljoin(section_url + path, href), label) for href, _, label in links] == [
            ("https://example.test/", "Weekly Digest"),
            ("https://example.test/ai/", "AI Daily"),
        ]
        active = [label for _, attrs, label in links if f'aria-current="{current}"' in attrs]
        assert active == (["Weekly Digest"] if section == Path(".") else ["AI Daily"])


def test_in_place_build_updates_content_and_repairs_cached_html(tmp_path, archive_site):
    make_edition, build, section, _ = archive_site
    editions = [make_edition("2026-01-02"), make_edition("2026-01-01")]
    previous = tmp_path / "previous"
    stage = tmp_path / "stage"
    build(editions, previous)
    build(editions, stage, previous_output_dir=previous)
    changed = section / "archive/2026-01-01.html"
    damaged = section / "archive/2026-01-02.html"
    original = (previous / changed).read_bytes()
    intact = (stage / damaged).read_bytes()
    # Damage only the body without changing the cache marker.
    (stage / damaged).unlink()
    (stage / damaged).write_bytes(intact.replace(b"<!DOCTYPE html>", b"broken"))
    editions[1]["stories"][0]["title"] = "Renamed archived story"

    build(editions, stage)

    assert b"Renamed archived story" in (stage / changed).read_bytes()
    assert (previous / changed).read_bytes() == original
    assert (stage / damaged).read_bytes() == intact


def test_template_include_changes_invalidate_the_dated_pages(tmp_path, archive_site):
    make_edition, build, section, _ = archive_site
    output = tmp_path / "public"
    templates = tmp_path / "templates"
    shutil.copytree(TEMPLATE_DIR, templates)
    editions = [make_edition("2026-01-01")]
    build(editions, output, template_dir=templates)

    nav = templates / "edition_navigation.html.jinja"
    nav.write_text(nav.read_text().replace("Browse all editions", "See every edition"))
    build(editions, output, template_dir=templates)

    assert "See every edition" in (output / section / "archive/2026-01-01.html").read_text()


def test_archive_leads_are_escaped_and_only_latest_month_expanded(tmp_path):
    generate(
        tmp_path,
        [
            edition("2026-03-02", title="Quoted <script> & headline"),
            edition("2026-02-23", title="Earlier lead"),
        ],
    )
    page = html.parse(tmp_path / "archive/index.html")
    assert page.xpath("//details[@open]//time/@datetime") == ["2026-03-02"]
    assert page.xpath("//details//a/span/text()") == ["Quoted <script> & headline", "Earlier lead"]
    assert page.xpath("//script[not(@type)]/@src") == ["../archive.js"]
    assert not page.xpath("//script[not(@src or @type)]")
    assert json.loads(page.xpath('string(//script[@id="story-index"])'))[0][2] == (
        "Quoted <script> & headline"
    )


def test_social_cards_are_section_specific_and_reusable(tmp_path):
    generate(tmp_path, [edition()])
    ai_daily.generate_ai_site([ai_edition("2026-08-10")], tmp_path)
    for section in ("", "ai"):
        card = (tmp_path / section / "og.png").read_bytes()
        assert card == (STATIC_DIR / section / "og.png").read_bytes()
        assert int.from_bytes(card[16:20]) == 1200 and int.from_bytes(card[20:24]) == 630
    assert (tmp_path / "og.png").read_bytes() != (tmp_path / "ai/og.png").read_bytes()


def test_known_source_domains_label_the_intro_and_story(tmp_path):
    url = "https://github.com/example/project"
    issue = edition(articles=[make_article(source="Hacker News", url=url)])
    issue.update(intro="A new project.", intro_evidence=[{"url": url}])
    issue["stories"][0]["summary_source_url"] = url
    generate(tmp_path, [issue])
    page = html.parse(tmp_path / "index.html")
    assert page.xpath('//p[@class="intro-sources"]/a/text()') == ["GitHub"]
    assert page.xpath('//p[@class="story-source-links"]/a/text()') == ["GitHub"]


def test_weekly_watch_only_has_its_own_source_and_counts_each_outlet_once(tmp_path):
    issue = edition(articles=multi_outlet_story())
    story = issue["stories"][0]
    evidence_url = "https://example.org/source"
    story.update(watch_next="Will the change last?", watch_next_evidence=[{"url": evidence_url}])
    generate(tmp_path, [issue])
    page = html.parse(tmp_path / "index.html")
    assert page.xpath('//div[@class="briefing-notes"]//span/text()') == ["What to watch"]
    assert page.xpath('//p[@class="story-source-links"]/a/@href')[0] == evidence_url
    assert "Coverage from 3 outlets" in page.xpath("string(//footer)")
    assert evidence_url in (tmp_path / "feed.xml").read_text()


def test_december_weekly_notes_sources_and_dates_reach_every_reading_surface(tmp_path):
    import json

    from lxml import etree

    data = STATIC_DIR.parents[2] / "data/archive"
    issues = [json.loads((data / f"2026-12-{day}.json").read_text()) for day in ("14", "07")]
    generate(tmp_path, issues)
    for path in ["index.html", "archive/2026-12-14.html"]:
        page = html.parse(tmp_path / path)
        cards = page.xpath('//li[contains(@class,"story-card")]')
        assert len(cards) == 7
        for card, story in zip(cards, issues[0]["stories"], strict=True):
            assert card.xpath('.//span[@class="story-case-label"]/text()') == [
                "Why it matters",
                "What to watch",
            ]
            links = card.xpath('.//p[@class="story-source-links"]/a/@href')
            assert len(links) == len(set(links)) == story["source_count"]
            for key in ("why", "watch_next"):
                [evidence] = story[f"{key}_evidence"]
                assert evidence["url"] in links and evidence["evidence_id"]
                assert story[key] in card.text_content()
        assert "1,753 points on Hacker News" in cards[0].text_content()
        assert not page.xpath("//details")
    feed = etree.parse(tmp_path / "feed.xml").findtext("{*}entry/{*}content")
    assert feed.count("Why it matters") == feed.count("What to watch") == 7
    archive = html.parse(tmp_path / "archive/index.html")
    assert archive.xpath('//time/span[@class="date-day"]/text()') == ["14", "7"]
    home = html.parse(tmp_path / "index.html")
    assert home.xpath('//ul[@class="recent-editions"]//span[@class="date-day"]/text()') == ["7"]


def test_search_includes_every_story_and_links_to_the_dated_edition(tmp_path, archive_site):
    make, build, section, _ = archive_site
    day = "2026-12-18"
    issue = make(day)
    other = make(day, title="A </script><img src=x> & quoted story")
    issue["stories"].append(other["stories"][0])
    build([issue], tmp_path, site_url="https://example.org/news/")
    output = tmp_path / section
    assert (output / "archive.js").read_bytes() == (STATIC_DIR / "archive.js").read_bytes()
    index = html.parse(output / "archive/index.html")
    assert index.xpath('//*[@id="archive-search" and @hidden]')
    assert index.xpath('//*[@id="calendar"]//a/@href') == [f"{day}.html"]
    rows = json.loads(index.xpath('string(//script[@id="story-index"])'))
    assert len(rows) == 2 and rows[1][:3] == [day, 2, other["stories"][0]["title"]]
    assert rows[0][3] in index.xpath("//select/option/text()")
    assert rows[0][4]
    for path in ["index.html", "archive/index.html", f"archive/{day}.html"]:
        doc = html.parse(output / path)
        assert not doc.xpath('//img[@src="x"]')
        [schema] = doc.xpath('//script[@type="application/ld+json"]/text()')
        data = json.loads(schema)
        assert data["@type"] == "CollectionPage"
        assert data["url"] == doc.xpath('string(//link[@rel="canonical"]/@href)')
        assert data["url"] == doc.xpath('string(//meta[@property="og:url"]/@content)')
        assert data["name"] == doc.xpath("string(//title)")
        assert data["description"] == doc.xpath('string(//meta[@name="description"]/@content)')
        assert 0 < len(data["description"]) <= 160
        assert doc.xpath('string(//meta[@property="og:image"]/@content)').endswith("/og.png")
        entries = data["mainEntity"]["itemListElement"]
        if path == "archive/index.html":
            assert len(entries) == 1 and entries[0]["url"].endswith(f"/archive/{day}.html")
        else:
            assert data["datePublished"] == issue["generated_at"]
            assert len(entries) == 2 and entries[1]["url"].endswith(f"/archive/{day}.html#story-2")
            assert entries[1]["name"] == rows[1][2]
            assert doc.xpath('//li[@id="story-2"]')
            assert not doc.xpath("//script[@src]")


def test_no_absolute_search_metadata_without_an_origin(tmp_path, archive_site):
    make, build, section, _ = archive_site
    build([make("2026-12-18")], tmp_path, site_url="")
    for path in ["index.html", "archive/index.html", "archive/2026-12-18.html"]:
        doc = html.parse(tmp_path / section / path)
        assert not doc.xpath('//link[@rel="canonical"] | //script[@type="application/ld+json"]')
