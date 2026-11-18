"""Safe integration of the Gemini agent and ComplainSense pipeline.

Reuses the classification observation produced by the agent.
Does not classify the same complaint a second time.

Each request uses its own downstream pipeline instance.
The shared pipeline's classifier is never modified.

The agent cannot approve routing or bypass verification.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from src.pipeline.agent_controller import (
    AgentController,
    ControllerResult,
)
from src.pipeline.agent_schemas import (
    ClassificationResult,
    ComplaintInput,
)
from src.pipeline.end_to_end import (
    ComplainSensePipeline,
    PipelineResult,
)


@dataclass
class AgentPipelineResult:
    """Combined agent and downstream processing result."""

    complaint_id: str
    final_decision: Literal["ROUTE", "HUMAN_REVIEW"]
    agent_result: ControllerResult | None = None
    pipeline_result: PipelineResult | None = None
    escalation_reason: str | None = None


class AgentPipelineIntegration:
    """Join bounded agent execution with deterministic routing."""

    def __init__(
        self,
        controller: AgentController,
        pipeline: ComplainSensePipeline,
    ):
        self.controller = controller
        self.pipeline = pipeline

    def run(
        self,
        complaint: ComplaintInput,
    ) -> AgentPipelineResult:
        """Process one complaint without repeating classification."""

        try:
            agent_result = self.controller.run(complaint)
        except Exception as exc:
            return AgentPipelineResult(
                complaint_id=complaint.complaint_id,
                final_decision="HUMAN_REVIEW",
                escalation_reason=(
                    "Agent execution failed: "
                    f"{type(exc).__name__}"
                ),
            )

        if agent_result.status != "FINISHED":
            return AgentPipelineResult(
                complaint_id=complaint.complaint_id,
                final_decision="HUMAN_REVIEW",
                agent_result=agent_result,
                escalation_reason=(
                    "Agent did not complete successfully: "
                    f"{agent_result.status}"
                ),
            )

        classifications = [
            observation
            for observation in agent_result.observations
            if observation.get("tool") == "classify_complaint"
        ]

        if len(classifications) != 1:
            return AgentPipelineResult(
                complaint_id=complaint.complaint_id,
                final_decision="HUMAN_REVIEW",
                agent_result=agent_result,
                escalation_reason=(
                    "Expected exactly one classification result "
                    "from the agent."
                ),
            )

        try:
            classification = ClassificationResult.model_validate(
                classifications[0]["result"]
            )
        except (ValidationError, ValueError, TypeError, KeyError):
            return AgentPipelineResult(
                complaint_id=complaint.complaint_id,
                final_decision="HUMAN_REVIEW",
                agent_result=agent_result,
                escalation_reason=(
                    "Agent classification result was invalid."
                ),
            )

        def reuse_classification(
            item: ComplaintInput,
        ) -> ClassificationResult:
            if item.complaint_id != complaint.complaint_id:
                raise ValueError(
                    "Complaint ID changed during processing."
                )

            if item.complaint_text != complaint.complaint_text:
                raise ValueError(
                    "Complaint text changed during processing."
                )

            return classification

        try:
            request_pipeline = ComplainSensePipeline(
                classifier=reuse_classification,
                explanation_generator=(
                    self.pipeline.explanation_generator
                ),
                semantic_verifier=self.pipeline.semantic_verifier,
                routing_config=self.pipeline.routing_config,
            )

            pipeline_result = request_pipeline.run(complaint)

        except Exception as exc:
            return AgentPipelineResult(
                complaint_id=complaint.complaint_id,
                final_decision="HUMAN_REVIEW",
                agent_result=agent_result,
                escalation_reason=(
                    "Downstream pipeline failed: "
                    f"{type(exc).__name__}"
                ),
            )

        return AgentPipelineResult(
            complaint_id=complaint.complaint_id,
            final_decision=pipeline_result.final_decision,
            agent_result=agent_result,
            pipeline_result=pipeline_result,
            escalation_reason=pipeline_result.escalation_reason,
        )
