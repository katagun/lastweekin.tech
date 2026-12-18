"""Publication scripts against disposable repositories and a local remote."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lastweekintech.draft import save_draft

ROOT = Path(__file__).resolve().parents[1]
EDITION = "2026-08-10"
GIT = shutil.which("git")
BASH = shutil.which("bash")


def git(repo, *args):
    assert GIT is not None
    return subprocess.run(  # noqa: S603 - fixture-controlled arguments and repository
        [GIT, *args], cwd=repo, capture_output=True, text=True, check=True
    )


def write(repo, relative, text):
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def configure(repo):
    git(repo, "config", "user.name", "Review Test")
    git(repo, "config", "user.email", "test@example.test")


@pytest.fixture
def checkouts(tmp_path):
    remote = tmp_path / "upstream"
    git(tmp_path, "init", "-q", "--bare", "--initial-branch=main", str(remote))
    first = tmp_path / "first"
    git(tmp_path, "clone", "-q", str(remote), str(first))
    configure(first)
    write(first, ".gitignore", ".publication/\n")
    for product in ("", "ai/"):
        write(first, f"public/{product}index.html", "Original")
        write(first, f"data/{product}latest.json", "{}")
    for script in (
        "push_publication.sh",
        "publish_fallback.sh",
        "prepare_publication.sh",
        "render_weekly_preview.sh",
        "restore_publication.sh",
        "plan_pages_deployment.sh",
    ):
        (first / "scripts").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "scripts" / script, first / "scripts" / script)
    git(first, "add", ".")
    git(first, "commit", "-qm", "Baseline")
    git(first, "push", "-q", "origin", "main")

    second = tmp_path / "second"
    git(tmp_path, "clone", "-q", str(remote), str(second))
    configure(second)
    return first, second, remote


def script(repo, name, *args, env=None):
    assert BASH is not None
    return subprocess.run(  # noqa: S603 - fixture-controlled scripts and arguments
        [BASH, "scripts/" + name, *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )


@pytest.mark.parametrize(
    ("product", "command", "date_option", "extra_args"),
    [("weekly", "run", "--week", ["--skip-gate"]), ("ai_daily", "ai-daily", "--date", [])],
)
def test_generation_exports_only_the_current_attempt_draft(
    checkouts, tmp_path, product, command, date_option, extra_args
):
    checkout, _, _ = checkouts
    shim = tmp_path / "bin" / "uv"
    write(
        tmp_path,
        "bin/uv",
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$@" > "$RUNNER_TEMP/arguments"
if [[ "${CREATE_DRAFT:-}" == true ]]; then printf '{}\\n' > "${!#}"; fi
""",
    )
    shim.chmod(0o755)
    output = tmp_path / "outputs"
    draft = tmp_path / "validated-edition.json"
    env = os.environ | {
        "PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
        "GITHUB_RUN_ATTEMPT": "2",
        "EDITION_DATE": EDITION,
        "FORCE": "true",
        "SKIP_GATE": "true",
    }

    noop = script(checkout, "prepare_publication.sh", product, env=env | {"CREATE_DRAFT": "false"})
    assert noop.returncode == 0, noop.stderr
    assert not output.exists()

    prepared = script(
        checkout, "prepare_publication.sh", product, env=env | {"CREATE_DRAFT": "true"}
    )
    assert prepared.returncode == 0, prepared.stderr
    assert (tmp_path / "arguments").read_text().splitlines() == [
        "run",
        "--locked",
        "lastweekintech",
        command,
        date_option,
        EDITION,
        "--force",
        *extra_args,
        "--prepare-draft",
        str(draft),
    ]
    assert output.read_text().splitlines() == [
        f"edition={EDITION}",
        "artifact=validated-edition-2",
        f"sha256={hashlib.sha256(draft.read_bytes()).hexdigest()}",
    ]

    output.unlink()
    stale = script(checkout, "prepare_publication.sh", product, env=env)
    assert stale.returncode != 0
    assert not output.exists()


def test_two_publishers_keep_disjoint_updates_when_main_advances(checkouts, tmp_path):
    weekly, daily, remote = checkouts
    receipt = tmp_path / "published.txt"
    write(weekly, "public/index.html", "Weekly edition")
    write(daily, "public/ai/index.html", "Daily edition")

    first = script(weekly, "push_publication.sh", "weekly", EDITION)
    assert first.returncode == 0, first.stderr
    second = script(
        daily,
        "push_publication.sh",
        "daily",
        EDITION,
        env=os.environ | {"LWIT_PUBLISHED_REVISION_FILE": str(receipt)},
    )
    assert second.returncode == 0, second.stderr
    assert git(remote, "show", "main:public/index.html").stdout == "Weekly edition"
    assert git(remote, "show", "main:public/ai/index.html").stdout == "Daily edition"
    assert receipt.read_text().strip() == git(remote, "rev-parse", "main").stdout.strip()


def test_weekly_preview_renders_the_approved_draft_without_altering_the_checkout(
    checkouts, tmp_path
):
    checkout, _, remote = checkouts
    old = {"week": "2026-08-03", "stories": []}
    write(checkout, "data/archive/2026-08-03.json", json.dumps(old))
    git(checkout, "add", "data/archive")
    git(checkout, "commit", "-qm", "Add a prior edition")
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    draft = runner_temp / "validated-edition.json"
    edition = {"week": EDITION, "generated_at": f"{EDITION}T08:00:00Z", "stories": []}
    digest = save_draft(draft, "weekly", edition)

    shim = tmp_path / "bin" / "uv"
    write(
        tmp_path,
        "bin/uv",
        """#!/usr/bin/env bash
set -euo pipefail
[[ "$1 $2 $3" == 'run --locked lastweekintech' ]]
shift 3
exec "$PREVIEW_PYTHON" -m lastweekintech.main "$@"
""",
    )
    shim.chmod(0o755)
    env = os.environ | {
        "PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}",
        "PREVIEW_PYTHON": sys.executable,
        "RUNNER_TEMP": str(runner_temp),
        "EDITION_DATE": EDITION,
        "DRAFT_SHA256": digest,
    }
    prior_ref = git(remote, "rev-parse", "main").stdout
    result = script(checkout, "render_weekly_preview.sh", env=env)
    assert result.returncode == 0, result.stderr
    preview = runner_temp / "weekly-preview"
    assert (preview / "archive" / f"{EDITION}.html").is_file()
    assert (preview / "archive" / "2026-08-03.html").is_file()
    assert (preview / "feed.xml").is_file()
    assert (preview / "ai" / "index.html").read_text() == "Original"
    assert (checkout / "public" / "index.html").read_text() == "Original"
    assert git(checkout, "status", "--porcelain").stdout == ""
    assert git(remote, "rev-parse", "main").stdout == prior_ref


def test_retry_keeps_a_conflicting_local_publication_for_manual_recovery(checkouts):
    first, second, remote = checkouts
    write(first, "public/index.html", "First edition")
    write(second, "public/index.html", "Second edition")
    assert script(first, "push_publication.sh", "weekly", EDITION).returncode == 0
    rejected = script(second, "push_publication.sh", "weekly", EDITION)
    assert rejected.returncode != 0
    assert "Concurrent publisher changed public/index.html" in rejected.stderr
    assert git(remote, "show", "main:public/index.html").stdout == "First edition"
    assert git(second, "show", "HEAD:public/index.html").stdout == "Second edition"


def test_a_noop_publish_does_not_create_a_deployment_receipt(checkouts, tmp_path):
    weekly, _, _ = checkouts
    receipt = tmp_path / "receipt.txt"
    result = script(
        weekly,
        "push_publication.sh",
        "weekly",
        EDITION,
        env=os.environ | {"LWIT_PUBLISHED_REVISION_FILE": str(receipt)},
    )
    assert result.returncode == 0, result.stderr
    assert not receipt.exists()


@pytest.fixture
def pages_api(tmp_path):
    shim = tmp_path / "pages-bin" / "gh"
    shim.parent.mkdir()
    shim.write_text("""#!/usr/bin/env bash
set -euo pipefail
if [[ "$*" == 'api --paginate --slurp repos/owner/repo/actions/artifacts?'* ]]; then
  cat "$PAGES_TEST_DATA/artifacts.json"
elif [[ "$1" == api && "$2" == repos/owner/repo/actions/runs/* ]]; then
  cat "$PAGES_TEST_DATA/run-${2##*/}.json"
else
  [[ "$*" == 'run download '* ]]
  cp "$PAGES_TEST_DATA/receipt-$3.json" "$9/revision.json"
fi
""")
    shim.chmod(0o755)
    files = tmp_path / "pages-api"
    files.mkdir()

    def record(run_id, tree, *, path=".github/workflows/deploy-pages.yml", conclusion="success"):
        write(
            files,
            f"run-{run_id}.json",
            json.dumps({
                "path": path,
                "head_branch": "main",
                "head_repository": {"full_name": "owner/repo"},
                "status": "completed",
                "conclusion": conclusion,
                "run_attempt": 1,
            }),
        )
        write(files, f"receipt-{run_id}.json", json.dumps({"tree": tree, "attempt": 1}))

    def plan(repo, run_ids, *, event="workflow_run"):
        write(
            files,
            "artifacts.json",
            json.dumps([
                {
                    "artifacts": [
                        {
                            "id": n,
                            "created_at": "2026-08-10T00:00:00Z",
                            "expired": False,
                            "workflow_run": {"id": n},
                        }
                        for n in run_ids
                    ],
                }
            ]),
        )
        scratch = tmp_path / f"pages-run-{len(list(tmp_path.glob('pages-run-*')))}"
        scratch.mkdir()
        output = scratch / "outputs"
        env = os.environ | {
            "PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_EVENT_NAME": event,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(scratch / "summary"),
            "GITHUB_RUN_ATTEMPT": "1",
            "RUNNER_TEMP": str(scratch),
            "PAGES_TEST_DATA": str(files),
        }
        result = script(repo, "plan_pages_deployment.sh", env=env)
        assert result.returncode == 0, result.stderr
        return output.read_text(), scratch / "revision.json"

    return record, plan


@pytest.mark.skipif(shutil.which("jq") is None, reason="workflow script uses jq")
def test_pages_recovers_a_successful_push_without_a_publisher_receipt(checkouts, pages_api):
    publisher, fresh, remote = checkouts
    record, plan = pages_api
    previous = git(remote, "rev-parse", "main:public").stdout.strip()
    record(1, previous)
    write(publisher, "public/index.html", "Pushed before receipt upload failed")
    assert script(publisher, "push_publication.sh", "weekly", EDITION).returncode == 0
    git(fresh, "pull", "--ff-only", "origin", "main")
    commit = git(fresh, "rev-parse", "HEAD").stdout.strip()
    tree = git(fresh, "rev-parse", "HEAD:public").stdout.strip()

    # A failed deployment and another workflow's receipt are not confirmation.
    record(2, tree, conclusion="failure")
    record(3, tree, path=".github/workflows/main.yml")
    decision, receipt = plan(fresh, [1, 2, 3])
    assert decision == "deploy=true\n"
    assert json.loads(receipt.read_bytes()) == {"commit": commit, "tree": tree, "attempt": 1}

    record(4, tree)
    write(fresh, "data/latest.json", '{"data_only": true}')
    git(fresh, "add", "data/latest.json")
    git(fresh, "commit", "-qm", "Data-only change")
    decision, receipt = plan(fresh, [1, 4])
    assert decision == "deploy=false\n"
    assert not receipt.exists()
    assert plan(fresh, [1, 4], event="workflow_dispatch")[0] == "deploy=true\n"


def test_manual_push_reuses_the_reviewed_build_and_its_explicit_date(checkouts, tmp_path):
    weekly, _, remote = checkouts
    shim = tmp_path / "bin" / "uv"
    shim.parent.mkdir()
    invocations = tmp_path / "builds.txt"
    shim.write_text("""#!/usr/bin/env bash
set -euo pipefail
shift 2
if [[ "$1" == python ]]; then
  shift
  exec "$TEST_PYTHON" "$@"
fi
[[ "$1 $2 $3" == "lastweekintech run --week" ]]
edition=$4
printf '%s\n' "$edition" >> "$BUILD_LOG"
mkdir -p data/archive public/archive
printf '{"week":"%s","stories":[]}\n' "$edition" > "data/archive/$edition.json"
cp "data/archive/$edition.json" data/latest.json
for output in index.html feed.xml sitemap.xml style.css archive.js archive/{index,"$edition"}.html
do
  printf 'Reviewed %s\n' "$edition" > "public/$output"
done
""")
    shim.chmod(0o755)
    env = os.environ | {
        "PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}",
        "TEST_PYTHON": sys.executable,
        "PYTHONPATH": str(ROOT / "src"),
        "BUILD_LOG": str(invocations),
    }
    built = script(weekly, "publish_fallback.sh", "--week", EDITION, env=env)
    assert built.returncode == 0, built.stderr
    assert git(weekly, "status", "--porcelain").stdout
    wrong = script(weekly, "publish_fallback.sh", "--push", "--week", "2026-08-17", env=env)
    assert wrong.returncode == 2

    result = script(weekly, "publish_fallback.sh", "--push", "--week", EDITION, env=env)
    assert result.returncode == 0, result.stderr
    assert invocations.read_text().splitlines() == [EDITION]
    published = git(remote, "show", f"main:data/archive/{EDITION}.json").stdout
    assert json.loads(published)["week"] == EDITION


@pytest.mark.skipif(shutil.which("jq") is None, reason="workflow script uses jq")
@pytest.mark.parametrize("override", [False, True])
def test_a_fresh_publisher_can_restore_and_push_an_approved_workflow_draft(
    checkouts, tmp_path, override
):
    _, checkout, remote = checkouts
    draft = tmp_path / "draft.json"
    data = json.loads((ROOT / "data" / "latest.json").read_bytes()) | {"week": EDITION}
    digest = save_draft(draft, "weekly", data, exceptions=["story_count"] if override else None)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text("""#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == api ]]; then
  [[ "$2" == "repos/owner/repo/actions/runs/123" ]]
  printf '{"head_repository":{"full_name":"owner/repo"},"head_branch":"%s",
          "path":".github/workflows/main.yml","status":"completed","event":"schedule"}\n' \
    "$TEST_HEAD_BRANCH"
else
  [[ "$*" == "run download 123 --repo owner/repo --name validated-edition-2 --dir "* ]]
  cp "$TEST_DRAFT" "$9/validated-edition.json"
fi
""")
    gh.chmod(0o755)
    uv = bin_dir / "uv"
    uv.write_text("""#!/usr/bin/env bash
set -euo pipefail
[[ "$1 $2" == "run --locked" ]]
shift 2
if [[ "$1" == python ]]; then
  shift
  exec "$TEST_PYTHON" "$@"
fi
[[ "$1 $2" == "lastweekintech publish-draft" ]]
shift
exec "$TEST_PYTHON" -m lastweekintech.main "$@"
""")
    uv.chmod(0o755)
    output = tmp_path / "outputs"
    env = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "TEST_PYTHON": sys.executable,
        "PYTHONPATH": str(ROOT / "src"),
        "TEST_DRAFT": str(draft),
        "TEST_HEAD_BRANCH": "main",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_OUTPUT": str(output),
        "RUNNER_TEMP": str(tmp_path),
        "DRAFT_SOURCE": "123/2",
        "DRAFT_SHA256": digest,
        "EDITION_DATE": EDITION,
    }
    args = ("restore_publication.sh", "weekly", ".github/workflows/main.yml")
    rejected = script(checkout, *args, env=env | {"TEST_HEAD_BRANCH": "review"})
    assert rejected.returncode == 2
    assert not output.exists()

    if override:
        rejected = script(checkout, *args, env=env)
        assert rejected.returncode != 0 and "requires --skip-gate" in rejected.stderr
        assert not output.exists()
        env |= {"SKIP_GATE": "true"}

    restored = script(checkout, *args, env=env)
    assert restored.returncode == 0, restored.stderr
    assert output.read_text() == f"edition={EDITION}\n"
    pushed = script(checkout, "push_publication.sh", "weekly", EDITION)
    assert pushed.returncode == 0, pushed.stderr
    archived = git(remote, "show", f"main:data/archive/{EDITION}.json").stdout
    assert json.loads(archived) == data
