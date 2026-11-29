"""Offline tests for the rolling API request budget."""

import pytest

from src.llm.request_budget import (
    RequestBudget,
    RequestBudgetAborted,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.delays = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.now += seconds


def make_budget(fake, maximum=8, window=60.0):
    return RequestBudget(
        max_requests=maximum,
        window_seconds=window,
        clock=fake.monotonic,
        sleep=fake.sleep,
    )


def test_eight_requests_allowed_without_waiting():
    fake = FakeClock()
    budget = make_budget(fake)

    for _ in range(8):
        budget.acquire()

    assert budget.attempts == 8
    assert fake.delays == []


def test_ninth_request_waits_for_window():
    fake = FakeClock()
    budget = make_budget(fake)

    for _ in range(8):
        budget.acquire()

    fake.now = 8.0
    budget.acquire()

    assert fake.delays == [52.0]
    assert fake.now == 60.0
    assert budget.attempts == 9


def test_rolling_window_releases_old_requests():
    fake = FakeClock()
    budget = make_budget(fake, maximum=2)

    budget.acquire()

    fake.now = 30.0
    budget.acquire()

    fake.now = 60.0
    budget.acquire()

    assert budget.attempts == 3
    assert fake.delays == []


def test_abort_prevents_additional_requests():
    fake = FakeClock()
    budget = make_budget(fake)

    budget.acquire()
    budget.abort()

    with pytest.raises(RequestBudgetAborted):
        budget.acquire()

    assert budget.aborted is True
    assert budget.attempts == 1


@pytest.mark.parametrize(
    "maximum,window",
    [
        (0, 60),
        (-1, 60),
        (8, 0),
        (8, -1),
    ],
)
def test_invalid_configuration_rejected(maximum, window):
    with pytest.raises(ValueError):
        RequestBudget(
            max_requests=maximum,
            window_seconds=window,
        )


def test_independent_budget_instances():
    fake = FakeClock()

    first = make_budget(fake, maximum=1)
    second = make_budget(fake, maximum=1)

    first.acquire()
    second.acquire()

    assert first.attempts == 1
    assert second.attempts == 1
    assert fake.delays == []
