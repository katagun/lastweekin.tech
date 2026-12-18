# LastWeekIn.Tech

## Overview

LastWeekIn.Tech is a Python pipeline that publishes a weekly "Top-7" tech
digest as a static site. It aggregates RSS feeds and Hacker News, deduplicates
coverage of the same event into stories, ranks them, summarizes each with an
LLM, and writes the result as JSON plus a static site. The weekly digest runs
every Monday at 08:00 UTC. The AI Daily briefing covers AI news from the
previous 24 hours and runs every day at 13:07 UTC.

## Features

- **Multi-source aggregation**: RSS and Atom feeds plus Hacker News, over a
  configurable time window.
- **Real importance signal**: Hacker News point totals come from the Algolia
  search API and are matched onto the same story as covered by other outlets.
- **Story clustering**: fuzzy title matching groups multiple outlets' coverage
  of one event, with exact-URL deduplication first.
- **Transparent scoring**: Hacker News traction and recency each contribute
  up to their configured weight. Breadth adds the source weight for every
  additional distinct outlet.
- **AI coverage floor**: at least half the digest is AI-related, promoted from
  the ranking only when the week falls short — never capped.
- **LLM summaries**: any OpenAI-compatible endpoint, with an ordered model
  fallback chain and sentence-boundary trimming of truncated output.
- **Publish gate**: a digest that is short, duplicated or missing summaries
  fails the run instead of replacing last week's edition.
- **Archive**: every edition is kept as JSON and gets its own page.
- **Subscribable**: an Atom feed, a sitemap and social cards — no email required.
- **Measurable**: deterministic summary-quality checks with a golden set, and a
  per-run metrics record in `data/runs/`.

## Setup

This project uses Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
cp .env.example .env
```

Fill in `.env` with your credentials.

- `OPENROUTER_API_KEY` is required for summaries in both products. Get one from
  [OpenRouter](https://openrouter.ai/keys).
- `PERPLEXITY_API_KEY` is optional. It enables the weekly consensus check and
  additional AI Daily coverage.
- `HF_TOKEN` is optional. It enables any Hugging Face fallback models configured
  for the weekly digest.

## Usage

```bash
uv run --locked --env-file .env lastweekintech run
uv run --locked --env-file .env lastweekintech ai-daily
```

The weekly digest writes edition data to `data/` and the site to `public/`.
AI Daily uses `data/ai/` and `public/ai/`. Each site's `index.html` shows
the latest edition, `archive/index.html` groups editions by year and month, and
`archive/<date>.html` is the permanent URL for a dated edition. Each site
has its own `feed.xml` and `sitemap.xml`.

The [Weekly archive](https://lastweekin.tech/archive/index.html) and
[AI Daily archive](https://lastweekin.tech/ai/archive/index.html) search
every headline, topic and source within that edition. Enter a date such as
`Dec 7, 2026` or `2026-12` to narrow results. Search runs locally in the
browser. Filters stay in the URL fragment when you open a result and go
back. Without JavaScript, the monthly edition list remains available.

Results link directly to a story on its dated page. Each edition and
archive also includes a description, social card links and JSON-LD
describing the visible list and its permanent destinations.

The Weekly Digest opens with a short overview of several stories. Each summary
aims for 60–90 words in two paragraphs. The editor writes **Why it matters**
and **What to watch** for each story. The site and Atom feed omit notes that
fail citation checks or final review. The story footer lists the reporting,
any separate analysis source and other outlets together. Weekly editions store
their article links in `source_urls` when multiple outlets covered the story.
Older editions may have only outlet names.

AI Daily keeps four or five full-width briefs. Its introduction draws on
different stories, and each factual account aims for 25–50 words. **Why it
matters** explains a consequence and **What to watch** identifies a signal to
follow. Both notes are optional. The same source list uses verified article
links from `source_verification`, keeping the publisher domains in the archive.

On both sites and in Atom, `summary_source_url` identifies the article used to
write the summary. The headline's `url` may point to different coverage.
Intros and analysis are optional. The editorial checks drop a note when its
source quote is missing from the supplied excerpt or its names, figures, or
wording fail the evidence checks. These checks screen for common problems.
They do not verify whether a source entails every claim.

| Option             | Applies to | Description                                                  |
| ------------------ | ---------- | ------------------------------------------------------------ |
| `--data-dir`, `-d` | Both       | Base directory for edition data (default `data`).            |
| `--site-dir`, `-s` | Both       | Base directory for site output (default `public`).           |
| `--config`, `-c`   | Both       | Path to an alternative `config.yaml`.                        |
| `--week`, `-w`     | Weekly     | Edition date, `YYYY-MM-DD`. Defaults to today in UTC.        |
| `--date`           | AI Daily   | Briefing date, `YYYY-MM-DD`. Defaults to today in UTC.       |
| `--dry-run`        | Both       | Print the edition as JSON without writing publication files. |
| `--force`          | Both       | Rebuild an edition that was already published.               |
| `--skip-gate`      | Weekly     | Allow story-count and missing-summary exceptions.            |
| `--no-metrics`     | Weekly     | Skip writing the run record under `data/runs/`.              |

Historical dates use the end of the selected UTC date as the curation cutoff.
Sources must still make articles from that window available. The newest dated
edition stays on the homepage.

```bash
uv run --locked --env-file .env lastweekintech run --dry-run
uv run --locked --env-file .env lastweekintech ai-daily --dry-run
```

### Review a saved draft

Pass `--draft-out` to either generation command to save a validated preview.
Review the stories and their source links in the JSON file, then publish
that file using the SHA-256 printed during generation. Publishing the draft
requires no provider credentials.

```bash
uv run --locked --env-file .env lastweekintech run --draft-out /tmp/lwit-weekly-draft.json
uv run --locked lastweekintech publish-draft /tmp/lwit-weekly-draft.json --sha256 APPROVED_SHA256
```

Use drafts from a trusted generator. The digest pins the reviewed bytes.
Pass `--force` to replace a different edition already published for that date.

For a hosted Weekly preview, dispatch **Weekly Tech Digest** on `main` with
`preview` enabled and the UTC edition date. Once that date has arrived, the
workflow generates a fresh draft and uploads `weekly-preview-DATE-ATTEMPT`
with the rendered HTML and Atom feed. The preview runs with read-only Git
permissions. Download and unzip the artifact, then open the dated page under
`archive/`. Serving the extracted directory over HTTP also lets you follow
the edition navigation locally. Use the normal publish inputs when you are
ready to release an edition.

## Development

Install Node.js 22 (see `.node-version`) with npm 10 for the formatting hooks.

```bash
uv sync --locked
npm ci --ignore-scripts
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
uv run --locked pytest
uv run --locked python -m evals.run
uv run --locked python -m evals.ai_daily_replay
uv run --locked python tools/check_models.py
```

The AI Daily replay runs in CI with frozen candidate samples. It compares
deterministic scoring with archived editorial choices where the samples
overlap, and measures duplicate events and claim-check errors. The samples
were recaptured after publication and cover a subset of the original intake.
Review the reported changes before updating the expected results.

Render the Weekly Digest and AI Daily social cards with the site's self-hosted
fonts. The browser dependency group also supports the post-deploy check, which
compares a running site to the local `public/` tree and checks font decoding
and archive search.

```bash
uv run --locked --group browser playwright install chromium --only-shell
uv run --locked --group browser python tools/make_og_image.py
uv run --locked --group browser python tools/check_pages.py https://lastweekin.tech/
```

CI runs the pre-commit checks, actionlint, ShellCheck and the test suite on
pull requests and pushes to `main`. The dependency audit workflow checks
the Python and Node lockfiles.

## How the pipeline works

```text
RSS feeds ─┐
           ├─→ dedupe by URL ─→ cluster by title ─→ score ─→ candidate pool
HN Algolia ┘                                                      │
                                                                  ▼
     publish ←─ gate ←─ summarize ←─ select top 7 ←─ categorize ←─ extract bodies
```

For Weekly, article bodies are downloaded only for the candidate pool after ranking.
Fetching every article of the week to decide seven slots would slow the pipeline.
Downloads run concurrently across hosts and are spaced
per host to stay polite. Body text is extracted with
[trafilatura](https://trafilatura.readthedocs.io/); a page that yields nothing
extractable (a PDF, a plain text file, a JavaScript-rendered shell) keeps its
place in the story with no content rather than being dropped.

AI Daily checks article links before ranking. It uses the final publisher
domain for coverage counts and source limits. It uses timestamps from the
publisher's page or its own feed. A recently modified article needs a visible
update or correction note dated inside the briefing window. Hacker News points
remain a ranking signal. Search can add verified articles, and the consensus
bonus requires coverage of the same story by two verified publishers.
Edition JSON records the source checks. The workflow attempt record includes
publisher counts, rejection reasons, and up to 30 links for manual review
when a source's date or update could not be confirmed. The separate
`archived_source_matches` list records the latest earlier edition, discovery
channels and verification outcome for each matching intake URL, even when
follow-ups are disabled. Matching uses normalized URLs. Reports omit query
strings and fragments.

Both pipelines reject extracted feed navigation and repeated timestamped
cards before they can become citations. The same checks protect fallback
copy, draft handoffs and publication. A link to downloadable weights
alone does not establish an open-source license.

AI Daily treats structured collection pages, search results and recognizable
newsletter editions as discovery sources. Structured lists supply links from
the same publisher. A newsletter can link directly to reporting elsewhere.
AI Daily checks up to four links per issue and twelve extra pages per run,
with no nested expansion. Weekly also filters roundup titles before ranking.
Each article needs its own evidence and date. A collection's
timestamp, votes and search citations never transfer to the articles.

To preview AI Daily follow-ups, copy the bundled config, set
`ai_daily.follow_ups_enabled` to `true`, and pass the copy with `--config`.
A later, dated update to the same article can re-enter selection.
A selected follow-up cites the update in **What changed** and links to the most recent
earlier AI Daily edition that covered the article. The scheduled configuration keeps the
feature off for the rollout check. Numeric month/day/year notes require
an explicit US English page locale. A date-only note must match the
modification day, and the start of that day must fall inside the window.
A later modification alone cannot refresh an old note.

AI Daily asks for sentence IDs and resolves them against the selected
article before checking the factual account and any reserve picks. It screens
proposed headlines and rewrites against the selected sentences, then asks
the configured reviewer to check them within the same time budget.
A failed or missing review leaves the verified source account in place.
Follow-ups keep the cited update text. The archive records `source_title`
when the displayed headline changes, so repeat detection can use both titles.

New editions record the evidence IDs in sentence order under
`what_happened_evidence`, `why_it_matters_evidence`, and `watch_next_evidence`.
Weekly notes record source URLs and evidence IDs under `why_evidence` and
`watch_next_evidence`.
Both intros cite the stories that made the final edition and record source
URLs and evidence IDs in sentence order under `intro_evidence`.
An impact note explains a possible consequence. A watch note identifies an
observable action. Each must connect to its cited evidence without quoting the
whole premise. Both pipelines screen for repeated prose across sections and
retry missing or rejected fields within their model budgets using only
the final stories' citations, including Weekly stories promoted by the
selection rules. AI Daily keeps the previous edition live when the supported
stories and reserves fall below the briefing minimum.

## Configuration

`src/lastweekintech/config.yaml` drives everything. `${VAR}` values are read
from the environment at load time; an unset variable becomes `null`, which
disables the feature rather than passing a placeholder as a credential.

| Section       | Purpose                                                                                                                           |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `feeds`       | RSS/Atom sources. Hacker News is not listed here — see `hn`.                                                                      |
| `hn`          | Algolia lookup: `enabled`, `min_points`, `points_cap`, `limit`.                                                                   |
| `window_days` | How far back to look.                                                                                                             |
| `weights`     | Relative importance of `hn`, `src` (breadth) and `rec` (recency).                                                                 |
| `digest`      | `story_count`, `min_ai_stories`, `max_missing_summaries`, `max_low_quality_summaries`, `candidate_pool`, `repeat_lookback_weeks`. |
| `site_url`    | Absolute origin, used for the feed, sitemap, canonical links and cards.                                                           |
| `summarizer`  | Model chain, `max_tokens`, `max_input_chars`, `temperature`.                                                                      |

Unknown keys are rejected at load time, so a typo fails the run instead of
being silently ignored.

### Editorial models and costs

Claude Sonnet 5.5 selects stories for both editions and writes AI Daily.
GPT-5.6 Luna independently reviews AI Daily rewrites. Claude Haiku 5.5
summarizes Weekly stories and fills missing editorial notes in both editions.
Selection can fall back to Haiku and then Gemini 3.7 Flash. Daily repairs can
fall back to Gemini. Weekly repairs can fall back to Sonnet 5.5.
The separate Perplexity search stage is unchanged.

After the last repair, Luna checks each intro and note against its own cited
sentences. Weekly summaries are checked against the excerpt the summarizer
actually used. A proposed 8–12 word Weekly headline must also pass review
against the approved summary. Otherwise the site uses the original headline.
The archive keeps the original in `source_title` when the headline changes.
Only field IDs can be approved. A failed final check removes
unapproved text and its evidence links. The Weekly publication gate still
applies to missing summaries. Daily retains verified facts when a rewrite
fails review.

If either note is missing after review, the first repair model gets one
batch of gaps on verified stories within the remaining deadline. The
pipeline discards reused drafts, repeated openings, stock phrases and
invalid citations. A separate review must approve each replacement. This
adds at most two requests per edition. Previously approved fields stay
intact, and unsupported notes stay blank.

Set `repair_models` and `review_model` under `editor` and `ai_daily.briefing`
to configure each edition. Omitting the reviewer disables the extra final
check for custom configurations. OpenRouter editorial responses use strict JSON schemas.
The model sees short labels such as `C2S1` for candidate 2, sentence 1.
The pipeline restores the original evidence IDs before validating citations.
Weekly summaries use plain prose and pass through local quality checks.

Each entry in the run record's `model_attempts` includes the stage, model,
outcome and any prompt, completion and reasoning token counts reported by
the provider. OpenRouter's `cost` is in credits. A missing value means
the charge is unknown, including when a request times out. Count rejected
responses when adding up spend.

For a paid, read-only comparison with Sonnet 5 and Haiku 4.5, run
`uv run --locked python -m evals.model_benchmark` with `OPENROUTER_API_KEY`
or enable **benchmark** when manually dispatching **Model availability**.
Both runs use the same schemas and archived inputs with fallbacks disabled.
Select **configured_only** to exercise the production fallback chains and
skip the baseline instead. The Daily sample requests two to three picks
per date from small archived pools. Scheduled
editions continue to require at least four supported picks.
This checks a small sample of previously published stories and a deliberate
role reversal. It cannot measure selection recall or predict full edition costs.

The configured benchmark requires valid final reviews, a successful
role-reversal check, both Weekly summaries, at least one Weekly impact and watch note, and
at least one accepted Daily rewrite, impact and watch note across the sample.
The benchmark checks each date for supported picks and each call for cost.
Intros are optional when no distinct background is available.

To isolate Weekly repairs, enable **benchmark** and **repairs_only** or run
`REPAIRS_ONLY=true uv run --locked python -m evals.model_benchmark`.
This mode takes precedence over **configured_only**. It compares Sonnet 5,
Sonnet 5.5 and Haiku 5.5 on the same nine archived stories with no fallback.
Each model sees the first sentence as a fixed summary and the archived
account as evidence. Luna evaluates the surviving fields. Scores separate
repair charges from review charges. These are small, single-run samples.

### Editorial quality report

Download the **editorial-quality** artifact from the
[Editorial quality report workflow](https://github.com/katagun/lastweekin.tech/actions/workflows/editorial-report.yml)
or generate the offline HTML locally with
`uv run --locked python tools/editorial_report.py editorial-quality.html`.
The report refreshes after edition workflows finish and can run manually.
It stays outside the public site.

Filter by edition and period to see section coverage, repeated text, model
outcomes, fallbacks, final review approvals and reported OpenRouter charges.
The period ends at the latest archived edition. Older editions may lack
attempt records or cost data. An asterisk marks a partial total across
recorded calls. Coverage measures presence. Use the flags to inspect prose.

After uploading the report, the workflow runs
`uv run --locked python tools/check_editorial.py` on both latest editions.
Missing sections or note citations, unexpected story counts, potential
duplicates and AI Daily items without an AI signal in the headline or
account produce GitHub Actions annotations and a failed report check.
Publication and deployment run independently. Inspect the flagged story
numbers in the workflow summary before making a correction.

### Desktop and mobile visual checks

CI compares the approved pages and the current renderer with identical
archived stories in one Chromium session. It covers both front pages and
archives at 390px and 1280px in light and dark mode. The latest published
pages also get layout checks for clipping, dates, the masthead, source
links and analysis notes. Download the **visual-regressions** artifact
to inspect failures.

To reproduce locally, use the reference commit pinned in
`.github/workflows/ci.yml`.

```sh
reference=$(mktemp -d)
git archive 3f3a7ffbc9e449afaf074aca33dff2b59ae08eef data public | tar -x -C "$reference"
uv run --locked --group browser playwright install chromium --only-shell
uv run --locked --group browser python tools/check_visuals.py "$reference"
```

For an intentional design change, inspect the before and after images,
then update the reference in CI and this command to the reviewed commit
containing the regenerated pages. Routine story changes need no refresh.

## Deployment

The site is served from `public/` by GitHub Pages at
<https://lastweekin.tech>, and that directory is the whole of what is
published. It is deliberately separate from the repository root: the Pages
artifact is uploaded from `public/` alone, so `src/`, `tests/`, `data/` and
`evals/` are never served from the site.

The Pages workflow runs on pushes to `main` that change `public/**` and
after **Weekly Tech Digest** or **AI Daily Briefing** finishes. It checks
the current `main` even if a publishing job failed after its push.
Automatic checks after a publishing run compare the `public/` tree with
the last confirmed deployment. Pages records the Git revision and tree
it deployed. To retry deployment directly, dispatch **Deploy site to
GitHub Pages** on `main`.

Pages serves static files with fixed headers and no per-path configuration, so
two things are worth knowing: `feed.xml` is served as `application/xml` rather
than the registered `application/atom+xml` (readers accept it, but it is not
the canonical type), and the URLs in the sitemap and feed are served verbatim
with no `cleanUrls`-style rewriting — which is what those files assume.

## Automation

Weekly and AI Daily each generate and validate the edition in a job with
read-only repository access. Only the generation step receives
`OPENROUTER_API_KEY` and the optional `PERPLEXITY_API_KEY`. Weekly generation
also accepts `HF_TOKEN`. A separate job with Git write access downloads the
approved draft, checks its SHA-256, product, and edition date, and renders the
site before committing the changes.

The workflows retain the validated draft for seven days as
`validated-edition-ATTEMPT`. You can rerun failed jobs to retry publishing a
draft from successful generation. To recover it in a new run, download and
review it, then dispatch the same workflow on `main` with the
`draft_source` in `RUN_ID/ATTEMPT` format and the reviewed `draft_sha256`
from the original generation step. Recovery publishes the saved edition
without contacting model providers. To generate again for an earlier edition,
specify its date. Enable **Force** or use `--force` in the CLI if the edition is
already published.

A weekly digest that fails validation leaves the previous edition live.
The workflow's **Allow story-count and missing-summary exceptions** option
and the CLI's `--skip-gate` flag waive those two checks. Story links, summary
citations, and summary quality still have to pass validation. Drafts that used
these exceptions record them and require the same option when recovered.

For a manual weekly publication from an up-to-date `main`, run
`scripts/publish_fallback.sh --week YYYY-MM-DD`. Review the dated JSON and
HTML, then run `scripts/publish_fallback.sh --push` to publish that build.
