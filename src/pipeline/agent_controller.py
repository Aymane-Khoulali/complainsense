"""Bounded tool-execution controller for the ComplainSense agent.

The planner is injected so deterministic test planners can be
replaced by Gemini later.

This module does not make final routing decisions.
"""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.agent_schemas import (
    AgentTraceEntry,
    ComplaintInput,
    ToolName,
    ToolRequest,
)


MAX_TOOL_CALLS = 5
MAX_RETRIEVAL_ATTEMPTS = 2


class ControllerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    tool_calls: int = Field(ge=0)
    retrieval_attempts: int = Field(ge=0)
    observations: list[dict[str, Any]]
    agent_trace: list[AgentTraceEntry]
    stop_reason: str | None = None


Planner = Callable[
    [ComplaintInput, list[dict[str, Any]]],
    ToolRequest,
]

ToolHandler = Callable[[ComplaintInput], Any]


class AgentController:
    """Execute agent-selected tools within strict limits."""

    def __init__(
        self,
        planner: Planner,
        tools: dict[ToolName, ToolHandler],
        max_tool_calls: int = MAX_TOOL_CALLS,
        max_retrieval_attempts: int = MAX_RETRIEVAL_ATTEMPTS,
    ):
        if max_tool_calls < 1 or max_tool_calls > MAX_TOOL_CALLS:
            raise ValueError(
                "max_tool_calls must be between 1 and 5."
            )

        if (
            max_retrieval_attempts < 0
            or max_retrieval_attempts > MAX_RETRIEVAL_ATTEMPTS
        ):
            raise ValueError(
                "max_retrieval_attempts must be between 0 and 2."
            )

        allowed = {
            "classify_complaint",
            "retrieve_similar_cases",
            "verify_evidence",
        }

        if not set(tools).issubset(allowed):
            raise ValueError("Unsupported tool registered.")

        self.planner = planner
        self.tools = tools
        self.max_tool_calls = max_tool_calls
        self.max_retrieval_attempts = max_retrieval_attempts

    def run(self, complaint: ComplaintInput) -> ControllerResult:
        observations: list[dict[str, Any]] = []
        trace: list[AgentTraceEntry] = []

        tool_calls = 0
        retrieval_attempts = 0

        def record(
            action: str,
            details: str,
            tool_name: ToolName | None = None,
        ) -> None:
            trace.append(
                AgentTraceEntry(
                    step=len(trace) + 1,
                    action=action,
                    tool_name=tool_name,
                    details=details,
                )
            )

        def finish(status: str, reason: str) -> ControllerResult:
            record(status, reason)

            return ControllerResult(
                status=status,
                tool_calls=tool_calls,
                retrieval_attempts=retrieval_attempts,
                observations=observations,
                agent_trace=trace,
                stop_reason=reason,
            )

        while True:
            try:
                request = self.planner(complaint, observations)
            except Exception as exc:
                record(
                    "PLANNER_ERROR",
                    f"Planner failed: {type(exc).__name__}",
                )
                return finish(
                    "HUMAN_REVIEW",
                    "The agent planner failed.",
                )

            if not isinstance(request, ToolRequest):
                return finish(
                    "HUMAN_REVIEW",
                    "Planner returned an invalid action.",
                )

            record(
                request.action,
                request.explanation,
                request.tool_name,
            )

            if request.action == "FINISH":
                return finish(
                    "FINISHED",
                    "Agent requested completion. "
                    "Final routing has not been evaluated.",
                )

            if request.action != "CALL_TOOL":
                return finish(
                    "HUMAN_REVIEW",
                    "Unsupported agent action.",
                )

            if request.tool_name is None:
                return finish(
                    "HUMAN_REVIEW",
                    "Tool action did not specify a tool.",
                )

            if tool_calls >= self.max_tool_calls:
                return finish(
                    "HUMAN_REVIEW",
                    "Maximum tool-call limit reached.",
                )

            if (
                request.tool_name == "retrieve_similar_cases"
                and retrieval_attempts
                >= self.max_retrieval_attempts
            ):
                return finish(
                    "HUMAN_REVIEW",
                    "Maximum retrieval-attempt limit reached.",
                )

            handler = self.tools.get(request.tool_name)

            if handler is None:
                return finish(
                    "HUMAN_REVIEW",
                    "Requested tool is unavailable.",
                )

            tool_calls += 1

            if request.tool_name == "retrieve_similar_cases":
                retrieval_attempts += 1

            try:
                result = handler(complaint)
            except Exception as exc:
                record(
                    "TOOL_ERROR",
                    f"Tool failed: {type(exc).__name__}",
                    request.tool_name,
                )
                return finish(
                    "HUMAN_REVIEW",
                    "Required tool execution failed.",
                )

            if isinstance(result, BaseModel):
                output = result.model_dump(mode="json")
            elif isinstance(result, dict):
                output = result
            else:
                return finish(
                    "HUMAN_REVIEW",
                    "Tool returned an unsupported result type.",
                )

            observations.append(
                {
                    "tool": request.tool_name,
                    "result": output,
                }
            )

            record(
                "TOOL_RESULT",
                f"Tool completed successfully. "
                f"Observation #{len(observations)} recorded.",
                request.tool_name,
            )
