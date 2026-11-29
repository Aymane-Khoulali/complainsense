"""Mocked integration tests for Gemini request budgeting."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import errors

from src.llm.gemini_client import (
    GeminiClient,
    GeminiClientError,
)
from src.llm.gemini_only_baseline import GeminiOnlyResponse
from src.llm.request_budget import RequestBudget


@pytest.fixture
def client_factory(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-key")

    with patch("src.llm.gemini_client.genai.Client") as sdk:
        def build(**kwargs):
            client = GeminiClient(
                use_cache=False,
                max_attempts=1,
                **kwargs,
            )
            return client, sdk.return_value.models.generate_content

        yield build


def classify(client):
    return client.generate_structured(
        prompt="Synthetic fictional banking complaint.",
        response_schema=GeminiOnlyResponse,
    )


def good_response():
    return SimpleNamespace(
        text='{"category":"banking"}'
    )


def test_success_emits_sanitized_request_events(client_factory):
    events = []
    budget = RequestBudget(max_requests=8)

    client, sdk_call = client_factory(
        request_budget=budget,
        request_callback=events.append,
    )

    sdk_call.return_value = good_response()

    result = classify(client)

    assert result.category == "banking"
    assert sdk_call.call_count == 1
    assert budget.attempts == 1

    assert [e["event"] for e in events] == [
        "gemini_request_started",
        "gemini_api_success",
    ]

    assert all(
        set(event) == {"event", "attempt", "model"}
        for event in events
    )

    assert all(event["attempt"] == 1 for event in events)


def test_shared_budget_counts_multiple_clients(client_factory):
    budget = RequestBudget(max_requests=8)

    first, sdk_call = client_factory(request_budget=budget)
    second, _ = client_factory(request_budget=budget)

    sdk_call.return_value = good_response()

    assert classify(first).category == "banking"
    assert classify(second).category == "banking"

    assert budget.attempts == 2
    assert sdk_call.call_count == 2


def test_http_429_aborts_future_sdk_requests(client_factory):
    events = []
    budget = RequestBudget(max_requests=8)

    client, sdk_call = client_factory(
        request_budget=budget,
        diagnostic_callback=events.append,
    )

    sdk_call.side_effect = errors.ClientError(
        429,
        {"error": {"message": "Synthetic rate limit"}},
    )

    with pytest.raises(GeminiClientError):
        classify(client)

    assert sdk_call.call_count == 1
    assert budget.attempts == 1
    assert budget.aborted is True
    assert len(events) == 1
    assert events[0]["http_status"] == 429

    with pytest.raises(
        GeminiClientError,
        match="request budget aborted",
    ):
        classify(client)

    assert sdk_call.call_count == 1
    assert budget.attempts == 1


def test_aborted_budget_is_shared_across_clients(client_factory):
    budget = RequestBudget(max_requests=8)

    first, sdk_call = client_factory(request_budget=budget)
    second, _ = client_factory(request_budget=budget)

    sdk_call.side_effect = errors.ClientError(
        429,
        {"error": {"message": "Synthetic rate limit"}},
    )

    with pytest.raises(GeminiClientError):
        classify(first)

    with pytest.raises(GeminiClientError):
        classify(second)

    assert sdk_call.call_count == 1
    assert budget.aborted is True


def test_broken_request_callback_does_not_change_result(client_factory):
    def broken_callback(event):
        raise RuntimeError("Synthetic callback failure")

    budget = RequestBudget(max_requests=8)

    client, sdk_call = client_factory(
        request_budget=budget,
        request_callback=broken_callback,
    )

    sdk_call.return_value = good_response()

    assert classify(client).category == "banking"
    assert budget.attempts == 1
    assert sdk_call.call_count == 1


def test_default_client_has_no_request_budget(client_factory):
    client, sdk_call = client_factory()

    sdk_call.return_value = good_response()

    assert client.request_budget is None
    assert classify(client).category == "banking"
    assert sdk_call.call_count == 1
