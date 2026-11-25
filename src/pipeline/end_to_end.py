"""End-to-end ComplainSense processing pipeline.

Connects classification, explanation generation, semantic
verification, and deterministic routing.

The classifier is injected so real and mock implementations
can share the same pipeline interface.

Automatic routing is disabled by default.
"""

from dataclasses import dataclass, field
from typing import Callable, Literal

from src.llm.explanation_generator import (
    ExplanationGenerator,
    ExplanationResult,
)
from src.pipeline.agent_schemas import (
    ClassificationResult,
    ComplaintInput,
)
from src.pipeline.routing_policy import (
    RoutingDecision,
    RoutingPolicyConfig,
    decide_route,
)
from src.verification.semantic_verifier import (
    SemanticVerificationResult,
    SemanticVerifier,
)


PipelineStage = Literal[
    "classification",
    "explanation",
    "verification",
    "routing",
    "completed",
]


@dataclass
class PipelineResult:
    """Complete or safely escalated complaint-processing result."""

    complaint_id: str
    final_decision: Literal["ROUTE", "HUMAN_REVIEW"]
    stage: PipelineStage
    recommended_category: str | None = None
    classifier_confidence: float | None = None
    classification: ClassificationResult | None = None
    explanation: ExplanationResult | None = None
    verification: SemanticVerificationResult | None = None
    routing: RoutingDecision | None = None
    escalation_reason: str | None = None
    execution_trace: list[str] = field(default_factory=list)


class ComplainSensePipeline:
    """Orchestrate complaint processing with fail-closed behavior."""

    def __init__(
        self,
        classifier: Callable[
            [ComplaintInput],
            ClassificationResult,
        ],
        explanation_generator: ExplanationGenerator,
        semantic_verifier: SemanticVerifier,
        routing_config: RoutingPolicyConfig | None = None,
    ):
        self.classifier = classifier
        self.explanation_generator = explanation_generator
        self.semantic_verifier = semantic_verifier
        self.routing_config = (
            routing_config or RoutingPolicyConfig()
        )

    def run(self, complaint: ComplaintInput) -> PipelineResult:
        """Process one complaint, escalating on stage failures."""

        trace = []
        classification = None
        explanation = None
        verification = None
        routing = None
        stage: PipelineStage = "classification"

        try:
            trace.append("Classification started")

            classification = self.classifier(complaint)

            if not isinstance(
                classification,
                ClassificationResult,
            ):
                raise TypeError(
                    "Classifier must return ClassificationResult."
                )

            trace.append("Classification completed")

            stage = "explanation"
            trace.append("Explanation generation started")

            explanation = self.explanation_generator.generate(
                complaint=complaint,
                recommended_category=(
                    classification.predicted_category
                ),
            )

            trace.append("Explanation generation completed")

            stage = "verification"
            trace.append("Semantic verification started")

            verification = self.semantic_verifier.verify(
                complaint=complaint,
                explanation=explanation,
            )

            trace.append("Semantic verification completed")

            stage = "routing"
            trace.append("Deterministic routing started")

            routing = decide_route(
                complaint_id=complaint.complaint_id,
                classification=classification,
                explanation=explanation,
                verification=verification,
                config=self.routing_config,
            )

            trace.append(
                f"Routing completed: {routing.final_decision}"
            )

            return PipelineResult(
                complaint_id=complaint.complaint_id,
                final_decision=routing.final_decision,
                stage="completed",
                recommended_category=(
                    classification.predicted_category
                ),
                classifier_confidence=classification.confidence,
                classification=classification,
                explanation=explanation,
                verification=verification,
                routing=routing,
                escalation_reason=routing.escalation_reason,
                execution_trace=trace,
            )

        except Exception as exc:
            trace.append(
                f"Pipeline stage failed: {stage}"
            )

            valid_classification = (
                classification
                if isinstance(
                    classification,
                    ClassificationResult,
                )
                else None
            )

            return PipelineResult(
                complaint_id=complaint.complaint_id,
                final_decision="HUMAN_REVIEW",
                stage=stage,
                recommended_category=(
                    valid_classification.predicted_category
                    if valid_classification is not None
                    else None
                ),
                classifier_confidence=(
                    valid_classification.confidence
                    if valid_classification is not None
                    else None
                ),
                classification=valid_classification,
                explanation=explanation,
                verification=verification,
                routing=routing,
                escalation_reason=(
                    f"Pipeline failure at {stage}: "
                    f"{type(exc).__name__}"
                ),
                execution_trace=trace,
            )
