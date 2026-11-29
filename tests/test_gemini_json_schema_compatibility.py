"""Regression tests for Gemini JSON Schema compatibility.

All API requests are simulated. No network calls or secrets used.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.llm.gemini_client import GeminiClient, GeminiClientError
from src.llm.gemini_only_baseline import GeminiOnlyResponse


@pytest.fixture
def mocked_client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-key")

    with patch("src.llm.gemini_client.genai.Client") as sdk:
        client = GeminiClient(
            model="gemini-3.5-flash-lite",
            use_cache=False,
            max_attempts=1,
        )
        yield client, sdk


def test_json_schema_sent_to_sdk(mocked_client):
    client, sdk = mocked_client

    sdk.return_value.models.generate_content.return_value = (
        SimpleNamespace(text='{"category":"banking"}')
    )

    result = client.generate_structured(
        prompt="Classify a fictional bank complaint.",
        response_schema=GeminiOnlyResponse,
    )

    assert result.category == "banking"

    kwargs = sdk.return_value.models.generate_content.call_args.kwargs
    config = kwargs["config"]

    assert kwargs["model"] == "gemini-3.5-flash-lite"
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == (
        GeminiOnlyResponse.model_json_schema()
    )
    assert config.response_schema is None


def test_invalid_category_fails_closed(mocked_client):
    client, sdk = mocked_client

    sdk.return_value.models.generate_content.return_value = (
        SimpleNamespace(text='{"category":"invented_label"}')
    )

    with pytest.raises(
        GeminiClientError,
        match="invalid structured JSON",
    ):
        client.generate_structured(
            prompt="Classify fictional complaint.",
            response_schema=GeminiOnlyResponse,
        )


def test_empty_response_fails_closed(mocked_client):
    client, sdk = mocked_client

    sdk.return_value.models.generate_content.return_value = (
        SimpleNamespace(text="")
    )

    with pytest.raises(
        GeminiClientError,
        match="empty response",
    ):
        client.generate_structured(
            prompt="Classify fictional complaint.",
            response_schema=GeminiOnlyResponse,
        )
