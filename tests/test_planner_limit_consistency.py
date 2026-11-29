"""Regression tests for Gemini planner/controller limit consistency.

All Gemini responses are mocked.
No network requests or evaluation datasets are used.
"""

from unittest.mock import MagicMock

import pytest

from src.evaluation.processor_factory import (
    FULL_AGENT_MAX_RETRIEVAL_ATTEMPTS,
    FULL_AGENT_MAX_TOOL_CALLS,
    build_experiment_processors,
)
from src.llm.gemini_planner import GeminiPlanner
from src.pipeline.agent_schemas import (
    ComplaintInput,
    ToolRequest,
)


@pytest.fixture
def complaint():
    return ComplaintInput(
        complaint_id="MOCK-LIMIT-001",
        complaint_text="A fictional unauthorized bank withdrawal.",
    )


@pytest.fixture
def fake_client():
    client = MagicMock()

    client.generate_structured.return_value = ToolRequest(
        action="FINISH",
        tool_name=None,
        explanation="Investigation complete.",
    )

    return client


def get_prompt(client):
    return client.generate_structured.call_args.kwargs["prompt"]


def test_factory_planner_and_controller_limits_match(fake_client):
    processors = build_experiment_processors(fake_client)

    full_agent = processors["full_agent"].__self__
    controller = full_agent.controller
    planner = controller.planner

    assert isinstance(planner, GeminiPlanner)

    assert controller.max_tool_calls == planner.max_tool_calls
    assert (
        controller.max_retrieval_attempts
        == planner.max_retrieval_attempts
    )

    assert planner.max_tool_calls == FULL_AGENT_MAX_TOOL_CALLS
    assert (
        planner.max_retrieval_attempts
        == FULL_AGENT_MAX_RETRIEVAL_ATTEMPTS
    )

    assert planner.max_tool_calls == 3
    assert planner.max_retrieval_attempts == 1


def test_factory_prompt_advertises_actual_limits(
    complaint,
    fake_client,
):
    processors = build_experiment_processors(fake_client)

    controller = processors["full_agent"].__self__.controller

    controller.planner(complaint, [])

    prompt = get_prompt(fake_client)

    assert "Maximum tool calls: 3." in prompt
    assert "Maximum retrieval attempts: 1." in prompt
    assert "Remaining tool calls: 3." in prompt
    assert "Remaining retrieval attempts: 1." in prompt

    assert "at most five tool calls" not in prompt
    assert "at most two retrieval attempts" not in prompt


def test_remaining_allowances_after_classification_and_retrieval(
    complaint,
    fake_client,
):
    planner = GeminiPlanner(
        fake_client,
        max_tool_calls=3,
        max_retrieval_attempts=1,
    )

    observations = [
        {
            "tool": "classify_complaint",
            "result": {},
        },
        {
            "tool": "retrieve_similar_cases",
            "result": {},
        },
    ]

    result = planner(complaint, observations)

    prompt = get_prompt(fake_client)

    assert result.action == "FINISH"

    assert "Remaining tool calls: 1." in prompt
    assert "Remaining retrieval attempts: 0." in prompt

    assert '"tool_calls_completed": 2' in prompt
    assert '"retrieval_attempts_completed": 1' in prompt

    assert (
        "Never request retrieval if the remaining "
        "retrieval allowance is zero."
    ) in prompt


def test_no_remaining_tool_calls_are_advertised(
    complaint,
    fake_client,
):
    planner = GeminiPlanner(
        fake_client,
        max_tool_calls=3,
        max_retrieval_attempts=1,
    )

    observations = [
        {"tool": "classify_complaint", "result": {}},
        {"tool": "retrieve_similar_cases", "result": {}},
        {"tool": "verify_evidence", "result": {}},
    ]

    planner(complaint, observations)

    prompt = get_prompt(fake_client)

    assert "Remaining tool calls: 0." in prompt
    assert "Remaining retrieval attempts: 0." in prompt

    assert (
        "Never request another tool if the remaining "
        "tool-call allowance is zero."
    ) in prompt


@pytest.mark.parametrize(
    "tool_limit,retrieval_limit",
    [
        (0, 0),
        (-1, 0),
        (3, -1),
        (3, 4),
        (True, 1),
        (3, True),
        (2.5, 1),
        (3, 0.5),
    ],
)
def test_invalid_planner_limits_rejected(
    fake_client,
    tool_limit,
    retrieval_limit,
):
    with pytest.raises(ValueError):
        GeminiPlanner(
            fake_client,
            max_tool_calls=tool_limit,
            max_retrieval_attempts=retrieval_limit,
        )


def test_valid_zero_retrieval_configuration(fake_client):
    planner = GeminiPlanner(
        fake_client,
        max_tool_calls=3,
        max_retrieval_attempts=0,
    )

    assert planner.max_tool_calls == 3
    assert planner.max_retrieval_attempts == 0


def test_controller_remains_independent_of_prompt(
    fake_client,
):
    processors = build_experiment_processors(fake_client)

    controller = processors["full_agent"].__self__.controller

    assert controller.max_tool_calls == 3
    assert controller.max_retrieval_attempts == 1

    assert "classify_complaint" in controller.tools
    assert "retrieve_similar_cases" in controller.tools

    assert "verify_evidence" not in controller.tools
