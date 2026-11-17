"""Unit tests for the bounded ComplainSense agent controller.

These tests use deterministic planners and fake tools.
No Gemini API calls are made.
"""

import pytest

from src.pipeline.agent_controller import AgentController
from src.pipeline.agent_schemas import ComplaintInput, ToolRequest


@pytest.fixture
def complaint():
    return ComplaintInput(
        complaint_id="MOCK-BANK-001",
        complaint_text=(
            "I noticed an unauthorized withdrawal "
            "from my checking account."
        ),
    )


def request_tool(name):
    return ToolRequest(
        action="CALL_TOOL",
        tool_name=name,
        explanation=f"Requesting {name} for analysis.",
    )


def finish_request():
    return ToolRequest(
        action="FINISH",
        explanation="The investigation is complete.",
    )


def sequence_planner(actions):
    """Return actions in sequence without using Gemini."""
    iterator = iter(actions)

    def planner(complaint, observations):
        return next(iterator)

    return planner


def test_successful_execution_and_trace(complaint):
    planner = sequence_planner([
        request_tool("classify_complaint"),
        request_tool("retrieve_similar_cases"),
        finish_request(),
    ])

    controller = AgentController(
        planner=planner,
        tools={
            "classify_complaint": lambda c: {
                "predicted_category": "banking",
                "confidence": 0.90,
            },
            "retrieve_similar_cases": lambda c: {
                "retrieved_cases": [],
            },
        },
    )

    result = controller.run(complaint)

    assert result.status == "FINISHED"
    assert result.tool_calls == 2
    assert result.retrieval_attempts == 1
    assert len(result.observations) == 2
    assert len(result.agent_trace) >= 5
    assert [entry.step for entry in result.agent_trace] == list(
        range(1, len(result.agent_trace) + 1)
    )

    assert result.observations[0]["tool"] == "classify_complaint"
    assert result.observations[1]["tool"] == "retrieve_similar_cases"


def test_maximum_five_tool_calls(complaint):
    actions = [
        request_tool("classify_complaint")
        for _ in range(6)
    ]

    controller = AgentController(
        planner=sequence_planner(actions),
        tools={
            "classify_complaint": lambda c: {
                "predicted_category": "banking",
            },
        },
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 5
    assert len(result.observations) == 5
    assert "tool-call limit" in result.stop_reason


def test_maximum_two_retrieval_attempts(complaint):
    actions = [
        request_tool("retrieve_similar_cases")
        for _ in range(3)
    ]

    controller = AgentController(
        planner=sequence_planner(actions),
        tools={
            "retrieve_similar_cases": lambda c: {
                "retrieved_cases": [],
            },
        },
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.retrieval_attempts == 2
    assert result.tool_calls == 2
    assert "retrieval-attempt limit" in result.stop_reason


def test_planner_exception_escalates(complaint):
    def broken_planner(complaint, observations):
        raise RuntimeError("Simulated planner failure")

    controller = AgentController(
        planner=broken_planner,
        tools={},
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 0
    assert any(
        entry.action == "PLANNER_ERROR"
        for entry in result.agent_trace
    )


def test_invalid_planner_response_escalates(complaint):
    controller = AgentController(
        planner=lambda c, obs: {"action": "FINISH"},
        tools={},
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 0
    assert "invalid action" in result.stop_reason


def test_missing_tool_name_escalates(complaint):
    controller = AgentController(
        planner=lambda c, obs: ToolRequest(
            action="CALL_TOOL",
            tool_name=None,
            explanation="Trying to call an unnamed tool.",
        ),
        tools={},
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 0
    assert "did not specify a tool" in result.stop_reason


def test_unavailable_tool_escalates(complaint):
    controller = AgentController(
        planner=lambda c, obs: request_tool("verify_evidence"),
        tools={},
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 0
    assert "unavailable" in result.stop_reason


def test_tool_failure_escalates(complaint):
    def broken_tool(complaint):
        raise RuntimeError("Simulated tool failure")

    controller = AgentController(
        planner=lambda c, obs: request_tool("classify_complaint"),
        tools={
            "classify_complaint": broken_tool,
        },
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 1
    assert any(
        entry.action == "TOOL_ERROR"
        for entry in result.agent_trace
    )


def test_unsupported_tool_output_escalates(complaint):
    controller = AgentController(
        planner=lambda c, obs: request_tool("classify_complaint"),
        tools={
            "classify_complaint": lambda c: "invalid string output",
        },
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 1
    assert "unsupported result type" in result.stop_reason


def test_invalid_configuration():
    planner = lambda c, obs: finish_request()

    with pytest.raises(ValueError, match="between 1 and 5"):
        AgentController(
            planner=planner,
            tools={},
            max_tool_calls=6,
        )

    with pytest.raises(ValueError, match="between 0 and 2"):
        AgentController(
            planner=planner,
            tools={},
            max_retrieval_attempts=3,
        )

    with pytest.raises(ValueError, match="Unsupported tool"):
        AgentController(
            planner=planner,
            tools={
                "invented_tool": lambda c: {},
            },
        )


def test_finish_does_not_automatically_route(complaint):
    controller = AgentController(
        planner=lambda c, obs: finish_request(),
        tools={},
    )

    result = controller.run(complaint)

    assert result.status == "FINISHED"
    assert result.tool_calls == 0
    assert result.stop_reason is not None
    assert "Final routing has not been evaluated" in result.stop_reason
