"""Fallback and elapsed deadlines with controlled providers."""

from threading import Event

import pytest

from lastweekintech import model_budget
from lastweekintech.config import SummarizerSettings
from lastweekintech.model_budget import ModelBudget
from lastweekintech.summarizer import Completion, Summarizer


def test_fallback_can_run_after_primary_timeout(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(model_budget.time, "monotonic", lambda: clock[0])

    def complete(model, messages, max_tokens):
        if model == "example/primary":
            clock[0] += 60
            raise TimeoutError("primary timeout")
        clock[0] += 1
        return Completion("The fallback answered.")

    config = SummarizerSettings("example/primary", fallback_models=["example/backup"])
    summarizer = Summarizer(config, complete=complete)
    assert summarizer.summarize("An article") == "The fallback answered."
    attempts = summarizer.budget.attempts
    assert [(a.outcome, a.elapsed_seconds) for a in attempts] == [("timeout", 60), ("accepted", 1)]


def test_request_wait_is_bounded_even_if_the_transport_has_not_returned():
    release = Event()
    sent = Event()

    def blocked(timeout):
        sent.set()
        return release.wait(3)

    budget = ModelBudget(attempt_seconds=0.1, stage_seconds=1)
    try:
        with pytest.raises(TimeoutError):
            budget.request(blocked)
        assert sent.is_set()
    finally:
        release.set()
