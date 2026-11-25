"""Shared data contracts for the ComplainSense AI agent."""

from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


Category = Literal[
    "debt_collection",
    "banking",
    "credit_reporting",
]

ToolName = Literal[
    "classify_complaint",
    "retrieve_similar_cases",
    "verify_evidence",
]

AgentAction = Literal[
    "CALL_TOOL",
    "FINISH",
]

FinalDecision = Literal[
    "ROUTE",
    "HUMAN_REVIEW",
]


class ComplaintInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: str = Field(min_length=1)
    complaint_text: str = Field(min_length=1)


class ClassificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predicted_category: Category
    class_probabilities: dict[Category, float]
    confidence: float = Field(ge=0, le=1)
    influential_features: list[str] = Field(default_factory=list)


class RetrievedCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: str
    similarity_score: float = Field(ge=-1, le=1)
    supporting_excerpt: str


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retrieved_cases: list[RetrievedCase] = Field(
        default_factory=list
    )


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verification_status: Literal[
        "SUPPORTED",
        "PARTIALLY_SUPPORTED",
        "UNSUPPORTED",
    ]
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)


class ToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: AgentAction
    tool_name: ToolName | None = None
    explanation: str = Field(min_length=1)


class AgentTraceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1)
    action: str
    tool_name: ToolName | None = None
    details: str


class AgentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complaint_id: str
    recommended_category: Category | None = None
    classifier_confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )
    supporting_evidence: list[str] = Field(
        default_factory=list
    )
    generated_explanation: str
    verification_status: str
    final_decision: FinalDecision
    escalation_reason: str | None = None
    agent_trace: list[AgentTraceEntry] = Field(
        default_factory=list
    )
