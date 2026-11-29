"""Regression tests for sanitized Gemini API diagnostics."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import errors

from src.llm.gemini_client import (
    GeminiClient,
    GeminiClientError,
)
from src.llm.gemini_only_baseline import GeminiOnlyResponse


@pytest.fixture
def client_factory(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-key")

    with patch("src.llm.gemini_client.genai.Client") as sdk:
        def build(callback=None, max_attempts=1):
            client = GeminiClient(
                model="gemini-3.5-flash-lite",
                use_cache=False,
                max_attempts=max_attempts,
                retry_delay=0,
                diagnostic_callback=callback,
            )
            return client, sdk.return_value.models.generate_content

        yield build


def generate(client):
    return client.generate_structured(
        prompt="A synthetic banking complaint.",
        response_schema=GeminiOnlyResponse,
    )


def synthetic_error(code):
    return errors.ClientError(
        code,
        {"error": {"message": "Synthetic API error"}},
    )


def test_rate_limit_diagnostic(client_factory):
    events = []
    client, generate_content = client_factory(events.append)

    generate_content.side_effect = synthetic_error(429)

    with pytest.raises(GeminiClientError) as caught:
        generate(client)

    assert isinstance(caught.value.__cause__, errors.APIError)
    assert caught.value.__cause__.code == 429

    assert events == [{
        "event": "gemini_api_failure",
        "http_status": 429,
        "error_category": "rate_limited",
        "attempt": 1,
        "model": "gemini-3.5-flash-lite",
    }]


def test_callback_failure_does_not_change_behavior(client_factory):
    def broken_callback(event):
        raise RuntimeError("Synthetic logging failure")

    client, generate_content = client_factory(broken_callback)

    generate_content.side_effect = synthetic_error(400)

    with pytest.raises(GeminiClientError) as caught:
        generate(client)

    assert isinstance(caught.value.__cause__, errors.APIError)
    assert caught.value.__cause__.code == 400
    assert generate_content.call_count == 1


def test_retry_diagnostics_and_success(client_factory):
    events = []
    client, generate_content = client_factory(
        events.append,
        max_attempts=2,
    )

    generate_content.side_effect = [
        synthetic_error(503),
        SimpleNamespace(text='{"category":"banking"}'),
    ]

    result = generate(client)

    assert result.category == "banking"
    assert generate_content.call_count == 2

    assert len(events) == 1
    assert events[0]["http_status"] == 503
    assert events[0]["error_category"] == "server_error"
    assert events[0]["attempt"] == 1


def test_success_does_not_emit_failure_event(client_factory):
    events = []
    client, generate_content = client_factory(events.append)

    generate_content.return_value = SimpleNamespace(
        text='{"category":"banking"}'
    )

    result = generate(client)

    assert result.category == "banking"
    assert events == []
