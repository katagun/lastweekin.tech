"""One elapsed-time budget for a provider fallback chain or summary stage."""

import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from threading import BoundedSemaphore, Thread
from typing import TypeVar

from openai import APITimeoutError

_T = TypeVar("_T")
_ACTIVE_REQUESTS = BoundedSemaphore(8)


class BudgetExhausted(TimeoutError):
    pass


@dataclass
class ModelAttempt:
    provider: str
    model: str
    outcome: str = "rejected"
    elapsed_seconds: float = 0
    stage: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost: float | None = None
    fields_checked: int | None = None
    fields_approved: int | None = None
    fallback: bool = False


class ModelBudget:
    def __init__(self, attempt_seconds: float, stage_seconds: float):
        self.attempt_seconds = attempt_seconds
        self.stage_seconds = stage_seconds
        self.active: ModelAttempt | None = None
        self.attempts: list[ModelAttempt] = []
        self.deadline: float | None = None

    def reset(self) -> None:
        self.attempts.clear()
        self.deadline = None

    def start_next_stage(self) -> None:
        """Start a new deadline while retaining earlier attempt metrics."""
        self.deadline = None

    @property
    def timeout(self) -> float:
        if self.deadline is None:
            return self.attempt_seconds
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise BudgetExhausted("Model stage deadline reached.")
        return min(self.attempt_seconds, remaining)

    def request(self, send: Callable[[float], _T]) -> _T:
        """Bound total wait time, including a response that dribbles data to the SDK."""
        deadline = time.monotonic() + self.timeout
        if not _ACTIVE_REQUESTS.acquire(timeout=self.timeout):
            raise TimeoutError("No model request slot became available before the deadline.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _ACTIVE_REQUESTS.release()
            raise TimeoutError("Model attempt deadline reached.")
        result: Future[_T] = Future()

        def run() -> None:
            try:
                result.set_result(send(remaining))
            except BaseException as exc:  # noqa: BLE001 - relay worker failures to the caller
                result.set_exception(exc)
            finally:
                _ACTIVE_REQUESTS.release()

        try:
            Thread(target=run, daemon=True).start()
        except RuntimeError:
            _ACTIVE_REQUESTS.release()
            raise
        return result.result(timeout=max(0, deadline - time.monotonic()))

    @contextmanager
    def attempt(self, provider: str, model: str, *, stage: str = "") -> Iterator[ModelAttempt]:
        started = time.monotonic()
        if self.deadline is None:
            self.deadline = started + self.stage_seconds
        if started >= self.deadline:
            raise BudgetExhausted("Model stage deadline reached.")
        attempt = ModelAttempt(provider, model, stage=stage)
        previous, self.active = self.active, attempt
        self.attempts.append(attempt)
        try:
            yield attempt
        except (APITimeoutError, TimeoutError):
            attempt.outcome = "timeout"
            raise
        except Exception:
            attempt.outcome = "error"
            raise
        finally:
            self.active = previous
            attempt.elapsed_seconds = round(time.monotonic() - started, 3)
