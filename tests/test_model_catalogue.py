"""Catalogue failures are distinct from missing models and broken chains."""

from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def check_models(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    return import_module("check_models")


def test_each_enabled_stage_is_checked_against_its_own_provider(config, monkeypatch, check_models):
    model = "example/shared"
    config.summarizer.model_name = model
    config.summarizer.huggingface_models = [model]
    config.summarizer.hf_token = "test-key"
    config.editor.model_name = model
    config.editor.fallback_models = ["example/editor-fallback"]
    config.ai_daily.enabled = False
    seen = []

    def catalogue(provider):
        seen.append(provider)
        return {model} if provider == "Hugging Face" else {"example/editor-fallback"}

    monkeypatch.setattr(check_models, "available_model_ids", catalogue)
    assert check_models.check(config) == 1
    assert set(seen) == {"Hugging Face", "OpenRouter"}
    assert set(check_models.configured_chains(config)) == {"Weekly summarizer", "Weekly editor"}


def test_provider_error_is_not_reported_as_a_broken_model_chain(
    config, monkeypatch, capsys, check_models
):
    def unavailable(provider):
        raise OSError("network failed")

    monkeypatch.setattr(check_models, "available_model_ids", unavailable)
    assert check_models.check(config) == 2
    output = capsys.readouterr()
    assert "catalogue unavailable" in output.err
    assert "no runnable model" not in output.out


def test_reports_a_confirmed_broken_chain(config, monkeypatch, capsys, check_models):
    config.editor.enabled = False
    config.ai_daily.enabled = False
    monkeypatch.setattr(check_models, "available_model_ids", lambda _: {"other/model"})
    assert check_models.check(config) == 3
    assert "Weekly summarizer has no runnable model" in capsys.readouterr().out


def test_production_review_and_repairs_are_checked(check_models):
    from lastweekintech.config import get_config

    chains = check_models.configured_chains(get_config())
    assert chains["Weekly review"] == chains["AI Daily review"]
    assert chains["AI Daily review"] == [("OpenRouter", "openai/gpt-5.6-luna")]
    for stage, backup in (
        ("Weekly editor repair", "anthropic/claude-sonnet-5.5"),
        ("AI Daily briefer repair", "google/gemini-3.7-flash"),
    ):
        assert chains[stage] == [
            ("OpenRouter", "anthropic/claude-haiku-5.5"),
            ("OpenRouter", backup),
        ]
