"""Integration tests for the ComplainSense agent components.

Uses fictional complaints and mocked Gemini decisions.
No external API calls are made.
"""

from unittest.mock import MagicMock

from src.llm.gemini_planner import GeminiPlanner
from src.pipeline.agent_controller import AgentController
from src.pipeline.agent_schemas import ComplaintInput, ToolRequest
from src.pipeline.mock_tools import (
    MOCK_COMPLAINTS,
    classify_complaint,
    retrieve_similar_cases,
)


def build_mock_tool_handlers():
    """Match the tools registered by the production full agent."""

    def classify(complaint):
        return classify_complaint(
            complaint_id=complaint.complaint_id,
            complaint_text=complaint.complaint_text,
        )

    def retrieve(complaint):
        return retrieve_similar_cases(
            complaint_text=complaint.complaint_text,
            top_k=3,
        )

    return {
        "classify_complaint": classify,
        "retrieve_similar_cases": retrieve,
    }


def test_agent_classifies_and_finishes():
    fake_client = MagicMock()

    fake_client.generate_structured.side_effect = [
        ToolRequest(
            action="CALL_TOOL",
            tool_name="classify_complaint",
            explanation="Get the classifier prediction.",
        ),
        ToolRequest(
            action="FINISH",
            tool_name=None,
            explanation="The initial investigation is complete.",
        ),
    ]

    controller = AgentController(
        planner=GeminiPlanner(fake_client),
        tools=build_mock_tool_handlers(),
    )

    complaint = ComplaintInput(
        complaint_id="MOCK-BANK-001",
        complaint_text=MOCK_COMPLAINTS["MOCK-BANK-001"],
    )

    result = controller.run(complaint)

    assert result.status == "FINISHED"
    assert result.tool_calls == 1
    assert result.retrieval_attempts == 0

    classification = result.observations[0]["result"]

    assert classification["predicted_category"] == "banking"
    assert classification["confidence"] == 0.90

    assert fake_client.generate_structured.call_count == 2
    assert result.agent_trace
    assert "Final routing has not been evaluated" in result.stop_reason


def test_agent_classifies_retrieves_and_finishes():
    fake_client = MagicMock()

    fake_client.generate_structured.side_effect = [
        ToolRequest(
            action="CALL_TOOL",
            tool_name="classify_complaint",
            explanation="Classify the complaint.",
        ),
        ToolRequest(
            action="CALL_TOOL",
            tool_name="retrieve_similar_cases",
            explanation="Retrieve contextual examples.",
        ),
        ToolRequest(
            action="FINISH",
            tool_name=None,
            explanation="Complete the investigation.",
        ),
    ]

    controller = AgentController(
        planner=GeminiPlanner(
            fake_client,
            max_tool_calls=3,
            max_retrieval_attempts=1,
        ),
        tools=build_mock_tool_handlers(),
        max_tool_calls=3,
        max_retrieval_attempts=1,
    )

    complaint = ComplaintInput(
        complaint_id="MOCK-DEBT-001",
        complaint_text=MOCK_COMPLAINTS["MOCK-DEBT-001"],
    )

    result = controller.run(complaint)

    assert result.status == "FINISHED"
    assert result.tool_calls == 2
    assert result.retrieval_attempts == 1

    tool_names = [
        item["tool"] for item in result.observations
    ]

    assert tool_names == [
        "classify_complaint",
        "retrieve_similar_cases",
    ]

    assert fake_client.generate_structured.call_count == 3

    assert (
        "Final routing has not been evaluated"
        in result.stop_reason
    )


def test_agent_stops_when_tool_limit_reached():
    fake_client = MagicMock()

    fake_client.generate_structured.return_value = ToolRequest(
        action="CALL_TOOL",
        tool_name="classify_complaint",
        explanation="Request another classification.",
    )

    controller = AgentController(
        planner=GeminiPlanner(fake_client),
        tools=build_mock_tool_handlers(),
    )

    complaint = ComplaintInput(
        complaint_id="MOCK-CREDIT-001",
        complaint_text=MOCK_COMPLAINTS["MOCK-CREDIT-001"],
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 5
    assert "tool-call limit" in result.stop_reason
    assert fake_client.generate_structured.call_count == 6


def test_agent_rejects_unavailable_verification_request():
    fake_client = MagicMock()

    fake_client.generate_structured.return_value = ToolRequest(
        action="CALL_TOOL",
        tool_name="verify_evidence",
        explanation="Attempt unsupported verification.",
    )

    controller = AgentController(
        planner=GeminiPlanner(
            fake_client,
            max_tool_calls=3,
            max_retrieval_attempts=1,
        ),
        tools=build_mock_tool_handlers(),
        max_tool_calls=3,
        max_retrieval_attempts=1,
    )

    complaint = ComplaintInput(
        complaint_id="MOCK-DEBT-001",
        complaint_text=MOCK_COMPLAINTS["MOCK-DEBT-001"],
    )

    result = controller.run(complaint)

    assert result.status == "HUMAN_REVIEW"
    assert result.tool_calls == 0
    assert result.retrieval_attempts == 0

    assert "planner failed" in result.stop_reason.lower()
    assert fake_client.generate_structured.call_count == 1
