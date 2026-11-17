"""Unit tests for the ComplainSense Gemini client.

All Gemini API responses are mocked.
No real API calls are made.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

import src.llm.gemini_client as gemini_module
from src.llm.gemini_client import (
    GeminiClient,
    GeminiClientError,
)


class ComplaintResponse(BaseModel):
    category: str
    explanation: str = Field(min_length=5)


VALID_JSON = (
    '{"category":"banking",'
    '"explanation":"Unauthorized checking account withdrawal."}'
)


@pytest.fixture
def setup_client(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    monkeypatch.setattr(
        gemini_module,
        "CACHE_DIR",
        tmp_path / "gemini_cache",
    )

    fake_sdk = MagicMock()

    monkeypatch.setattr(
        gemini_module.genai,
        "Client",
        lambda **kwargs: fake_sdk,
    )

    client = GeminiClient(
        use_cache=True,
        max_attempts=2,
        retry_delay=0,
    )

    yield client, fake_sdk

    client.close()


def test_structured_response(setup_client):
    client, fake_sdk = setup_client

    fake_sdk.models.generate_content.return_value = (
        SimpleNamespace(text=VALID_JSON)
    )

    result = client.generate_structured(
        "Analyze a banking complaint.",
        ComplaintResponse,
    )

    assert result.category == "banking"
    assert "withdrawal" in result.explanation
    assert fake_sdk.models.generate_content.call_count == 1


def test_cache_hit_avoids_second_api_call(setup_client):
    client, fake_sdk = setup_client

    fake_sdk.models.generate_content.return_value = (
        SimpleNamespace(text=VALID_JSON)
    )

    first = client.generate_structured(
        "Test caching.",
        ComplaintResponse,
    )

    second = client.generate_structured(
        "Test caching.",
        ComplaintResponse,
    )

    assert first == second
    assert fake_sdk.models.generate_content.call_count == 1


def test_retry_on_503(setup_client, monkeypatch):
    client, fake_sdk = setup_client

    temporary_error = gemini_module.errors.ServerError(
        503,
        {
            "error": {
                "code": 503,
                "message": "Service temporarily unavailable",
                "status": "UNAVAILABLE",
            }
        },
        None,
    )

    fake_sdk.models.generate_content.side_effect = [
        temporary_error,
        SimpleNamespace(text=VALID_JSON),
    ]

    monkeypatch.setattr(
        gemini_module.time,
        "sleep",
        lambda seconds: None,
    )

    result = client.generate_structured(
        "Test temporary failure.",
        ComplaintResponse,
    )

    assert result.category == "banking"
    assert fake_sdk.models.generate_content.call_count == 2


def test_no_retry_on_404(setup_client):
    client, fake_sdk = setup_client

    unavailable_model = gemini_module.errors.ClientError(
        404,
        {
            "error": {
                "code": 404,
                "message": "Model not found",
                "status": "NOT_FOUND",
            }
        },
        None,
    )

    fake_sdk.models.generate_content.side_effect = unavailable_model

    with pytest.raises(GeminiClientError, match="HTTP 404"):
        client.generate_structured(
            "Test unavailable model.",
            ComplaintResponse,
        )

    assert fake_sdk.models.generate_content.call_count == 1


def test_invalid_json_is_rejected(setup_client):
    client, fake_sdk = setup_client

    fake_sdk.models.generate_content.return_value = (
        SimpleNamespace(text='{"category":"banking"}')
    )

    with pytest.raises(
        GeminiClientError,
        match="invalid structured JSON",
    ):
        client.generate_structured(
            "Test invalid response.",
            ComplaintResponse,
        )


def test_empty_response_is_rejected(setup_client):
    client, fake_sdk = setup_client

    fake_sdk.models.generate_content.return_value = (
        SimpleNamespace(text=None)
    )

    with pytest.raises(
        GeminiClientError,
        match="empty response",
    ):
        client.generate_structured(
            "Test empty response.",
            ComplaintResponse,
        )


def test_blank_prompt_is_rejected(setup_client):
    client, fake_sdk = setup_client

    with pytest.raises(
        ValueError,
        match="Prompt cannot be empty",
    ):
        client.generate_structured(
            "   ",
            ComplaintResponse,
        )

    fake_sdk.models.generate_content.assert_not_called()


def test_invalid_retry_configuration(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    with pytest.raises(ValueError, match="at least 1"):
        GeminiClient(max_attempts=0)

    with pytest.raises(ValueError, match="negative"):
        GeminiClient(retry_delay=-1)
