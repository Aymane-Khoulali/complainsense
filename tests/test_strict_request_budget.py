"""Offline tests for the Gemini lifetime request cap."""

import pytest

from src.llm.request_budget import RequestBudgetAborted
from src.llm.strict_request_budget import StrictRequestBudget


def test_allows_requests_up_to_total_cap():
    budget = StrictRequestBudget(
        max_total_attempts=3,
        max_requests=8,
    )

    for _ in range(3):
        budget.acquire()

    assert budget.attempts == 3
    assert budget.remaining_attempts == 0
    assert not budget.aborted


def test_fourth_request_aborts_permanently():
    budget = StrictRequestBudget(
        max_total_attempts=3,
        max_requests=8,
    )

    for _ in range(3):
        budget.acquire()

    with pytest.raises(
        RequestBudgetAborted,
        match="Lifetime Gemini request cap reached",
    ):
        budget.acquire()

    assert budget.attempts == 3
    assert budget.aborted

    with pytest.raises(RequestBudgetAborted):
        budget.acquire()

    assert budget.attempts == 3


def test_expired_rolling_window_does_not_reset_total():
    budget = StrictRequestBudget(
        max_total_attempts=2,
        max_requests=8,
        window_seconds=0.001,
    )

    budget.acquire()
    budget.acquire()

    # Clear rolling timestamps to simulate an expired
    # rolling window without changing the lifetime count.
    with budget._lock:
        budget._timestamps.clear()

    with pytest.raises(RequestBudgetAborted):
        budget.acquire()

    assert budget.attempts == 2
    assert budget.aborted


@pytest.mark.parametrize(
    "invalid",
    [0, -1, 1.5, True, None],
)
def test_invalid_total_caps_rejected(invalid):
    with pytest.raises(ValueError):
        StrictRequestBudget(
            max_total_attempts=invalid,
        )


def test_rolling_rate_limit_contract_retained():
    budget = StrictRequestBudget(
        max_total_attempts=10,
        max_requests=2,
        window_seconds=60,
    )

    assert budget.max_requests == 2
    assert budget.window_seconds == 60
    assert budget.max_total_attempts == 10
    assert budget.attempts == 0
    assert budget.remaining_attempts == 10
