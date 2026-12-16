"""Guard the Actions permission boundary and the draft handoff."""

import json
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
WRITE_PERMISSIONS = {"contents": "write", "actions": "read"}


@pytest.mark.parametrize(
    ("filename", "product", "provider_keys"),
    [
        ("main.yml", "weekly", {"OPENROUTER_API_KEY", "PERPLEXITY_API_KEY", "HF_TOKEN"}),
        ("ai-daily.yml", "ai_daily", {"OPENROUTER_API_KEY", "PERPLEXITY_API_KEY"}),
    ],
)
def test_generation_passes_the_attempt_artifact_to_a_separate_writer(
    filename, product, provider_keys
):
    workflow = yaml.safe_load((WORKFLOWS / filename).read_text())
    assert workflow["permissions"] == {}
    jobs = workflow["jobs"]
    assert {job_id: job["permissions"] for job_id, job in jobs.items()} == {
        "generate": {"contents": "read"},
        "publish": WRITE_PERMISSIONS,
        "notify-failure": {"issues": "write"},
    }

    generate = jobs["generate"]
    checkout = next(
        step for step in generate["steps"] if "actions/checkout@" in step.get("uses", "")
    )
    assert checkout["with"]["persist-credentials"] is False
    prepare = next(step for step in generate["steps"] if step.get("id") == "prepare")
    assert prepare["run"] == f"bash scripts/prepare_publication.sh {product}"
    assert {key for key, expr in prepare["env"].items() if "secrets." in expr} == provider_keys
    for key in provider_keys:
        assert json.dumps(workflow).count(f"secrets.{key}") == 1
    assert generate["outputs"] == {
        field: f"${{{{ steps.prepare.outputs.{field} }}}}"
        for field in ("edition", "artifact", "sha256")
    }
    upload = next(step for step in generate["steps"] if step["name"] == "Upload validated draft")
    assert upload["with"]["name"] == "${{ steps.prepare.outputs.artifact }}"
    assert upload["with"]["if-no-files-found"] == "error"

    publish = jobs["publish"]
    assert publish["needs"] == "generate"
    assert (
        "needs.generate.result == 'success' && needs.generate.outputs.artifact != ''"
        in publish["if"]
    )
    assert "needs.generate.result == 'skipped'" in publish["if"]
    assert publish["uses"] == "./.github/workflows/publish-edition.yml"
    assert "secrets" not in publish
    assert publish["with"]["product"] == product
    assert publish["with"]["artifact"] == "${{ needs.generate.outputs.artifact }}"
    assert "needs.generate.outputs.sha256" in publish["with"]["sha256"]


def test_writer_has_no_generation_secrets_or_shared_dependency_cache():
    workflow = yaml.safe_load((WORKFLOWS / "publish-edition.yml").read_text())
    triggers = workflow.get("on") or workflow[True]  # PyYAML treats unquoted 'on' as a boolean.
    assert "secrets" not in triggers["workflow_call"]
    assert "secrets." not in json.dumps(workflow)
    publish = workflow["jobs"]["publish"]
    assert publish["permissions"] == WRITE_PERMISSIONS
    steps = {step["name"]: step for step in publish["steps"]}
    assert steps["Checkout current main"]["with"]["ref"] == "main"
    assert steps["Install uv"]["with"]["enable-cache"] is False
    assert steps["Download this run's validated draft"]["with"]["name"] == "${{ inputs.artifact }}"
    assert "publish-draft" in steps["Render the validated draft"]["run"]


def test_weekly_preview_cannot_enter_the_git_writer_issue_notifier_or_pages_deploy():
    workflow = yaml.safe_load((WORKFLOWS / "main.yml").read_text())
    triggers = workflow.get("on") or workflow[True]
    assert triggers["workflow_dispatch"]["inputs"]["preview"]["default"] is False
    assert "inputs.preview && 'weekly-digest-preview'" in workflow["concurrency"]["group"]
    jobs = workflow["jobs"]
    assert "!inputs.preview" in jobs["publish"]["if"]
    assert "!inputs.preview" in jobs["notify-failure"]["if"]
    assert "inputs.preview && 'Weekly Tech Digest preview'" in workflow["run-name"]
    pages = yaml.safe_load((WORKFLOWS / "deploy-pages.yml").read_text())
    assert "display_title != 'Weekly Tech Digest preview'" in pages["jobs"]["deploy"]["if"]

    generate = jobs["generate"]
    assert generate["permissions"] == {"contents": "read"}
    steps = {step["name"]: step for step in generate["steps"]}
    render = steps["Render Weekly preview"]
    upload = steps["Upload Weekly preview"]
    assert render["if"] == upload["if"] == "inputs.preview"
    assert render["env"]["DRAFT_SHA256"] == "${{ steps.prepare.outputs.sha256 }}"
    assert "secrets." not in json.dumps(render)
    assert upload["with"]["path"] == "${{ runner.temp }}/weekly-preview/"


def test_paid_benchmark_is_opt_in_and_read_only():
    workflow = yaml.safe_load((WORKFLOWS / "model-check.yml").read_text())
    option = workflow[True]["workflow_dispatch"]["inputs"]["benchmark"]
    assert option["type"] == "boolean" and option["default"] is False
    job = workflow["jobs"]["benchmark"]
    assert job["if"] == "github.event_name == 'workflow_dispatch' && inputs.benchmark"
    assert job["permissions"] == {"contents": "read"}
    assert job["steps"][0]["with"]["persist-credentials"] is False
    assert json.dumps(workflow).count("secrets.OPENROUTER_API_KEY") == 1
    assert "evals.model_benchmark" in job["steps"][-1]["run"]


def test_editorial_report_reads_main_without_publishing_or_using_model_keys():
    workflow = yaml.safe_load((WORKFLOWS / "editorial-report.yml").read_text())
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in json.dumps(workflow)
    assert set(workflow[True]["workflow_run"]["workflows"]) == {
        "Weekly Tech Digest",
        "AI Daily Briefing",
    }
    steps = workflow["jobs"]["report"]["steps"]
    assert steps[0]["with"] == {"ref": "main", "persist-credentials": False}
    assert steps[-2]["with"]["path"] == "editorial-quality.html"
    assert steps[-1]["run"] == "uv run --locked python tools/check_editorial.py"


def test_visual_job_compares_to_pinned_reference_and_preserves_diffs():
    workflow = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())
    assert workflow["permissions"] == {"contents": "read"}
    steps = workflow["jobs"]["visual"]["steps"]
    baseline = steps[1]["with"]
    assert len(baseline["ref"]) == 40 and int(baseline["ref"], 16)
    assert baseline["persist-credentials"] is False
    assert f"tools/check_visuals.py {baseline['path']}" in steps[-2]["run"]
    assert steps[-1]["if"] == "failure()"
    assert steps[-1]["with"]["path"] == "visual-artifacts"
