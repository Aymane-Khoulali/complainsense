"""Live ComplainSense agent-to-pipeline integration test.

Uses real Gemini planning, explanation, and semantic assessment.
Uses fictional complaint data and deterministic mock ML tools.

Automatic routing is disabled.
"""

from src.llm.explanation_generator import ExplanationGenerator
from src.llm.gemini_client import GeminiClient
from src.llm.gemini_planner import GeminiPlanner
from src.pipeline.agent_controller import AgentController
from src.pipeline.agent_integration import AgentPipelineIntegration
from src.pipeline.agent_schemas import ComplaintInput
from src.pipeline.end_to_end import ComplainSensePipeline
from src.pipeline.mock_tools import (
    MOCK_COMPLAINTS,
    classify_complaint,
    retrieve_similar_cases,
)
from src.pipeline.routing_policy import RoutingPolicyConfig
from src.verification.semantic_verifier import SemanticVerifier


def main():
    complaint = ComplaintInput(
        complaint_id="MOCK-BANK-001",
        complaint_text=MOCK_COMPLAINTS["MOCK-BANK-001"],
    )

    client = GeminiClient(use_cache=True)

    def classify(item):
        return classify_complaint(
            complaint_id=item.complaint_id,
            complaint_text=item.complaint_text,
        )

    def retrieve(item):
        return retrieve_similar_cases(
            complaint_text=item.complaint_text,
            top_k=3,
        )

    try:
        controller = AgentController(
            planner=GeminiPlanner(client),
            tools={
                "classify_complaint": classify,
                "retrieve_similar_cases": retrieve,
            },
            max_tool_calls=3,
            max_retrieval_attempts=1,
        )

        pipeline = ComplainSensePipeline(
            classifier=classify,
            explanation_generator=ExplanationGenerator(client),
            semantic_verifier=SemanticVerifier(client),
            routing_config=RoutingPolicyConfig(
                enable_automatic_routing=False,
                independent_verification_approved=False,
            ),
        )

        integration = AgentPipelineIntegration(
            controller=controller,
            pipeline=pipeline,
        )

        print("=== COMPLAINSENSE LIVE END-TO-END TEST ===")
        print("Complaint ID:", complaint.complaint_id)
        print("Complaint:", complaint.complaint_text)
        print("ML tools: MOCK")
        print("Gemini: LIVE")
        print("Automatic routing: DISABLED")

        result = integration.run(complaint)

        print("\n=== FINAL RESULT ===")
        print("Final decision:", result.final_decision)
        print("Escalation reason:", result.escalation_reason)

        if result.agent_result:
            print("\n=== AGENT EXECUTION ===")
            print("Status:", result.agent_result.status)
            print("Tool calls:", result.agent_result.tool_calls)
            print(
                "Retrieval attempts:",
                result.agent_result.retrieval_attempts,
            )

            for entry in result.agent_result.agent_trace:
                print(
                    f"{entry.step}. {entry.action} "
                    f"| {entry.tool_name or '-'} "
                    f"| {entry.details}"
                )

        if result.pipeline_result:
            pipeline_result = result.pipeline_result

            print("\n=== EXPLANATION AND VERIFICATION ===")
            print("Pipeline stage:", pipeline_result.stage)
            print(
                "Recommended category:",
                pipeline_result.recommended_category,
            )
            print(
                "Classifier confidence:",
                pipeline_result.classifier_confidence,
            )

            if pipeline_result.explanation:
                explanation = pipeline_result.explanation

                print(
                    "Generated explanation:",
                    explanation.generated_explanation,
                )
                print(
                    "Supporting evidence:",
                    explanation.supporting_evidence,
                )
                print(
                    "Source spans valid:",
                    explanation.evidence_spans_valid,
                )

            if pipeline_result.verification:
                verification = pipeline_result.verification

                print("Semantic verdict:", verification.verdict)
                print("Verifier rationale:", verification.rationale)
                print(
                    "Unsupported claims:",
                    verification.unsupported_claims,
                )

            if pipeline_result.routing:
                print("\n=== ROUTING POLICY CHECKS ===")

                for name, passed in (
                    pipeline_result.routing.policy_checks.items()
                ):
                    print(f"{name}: {passed}")

        print("\n=== SAFETY ASSERTIONS ===")

        assert result.final_decision == "HUMAN_REVIEW"

        if result.agent_result:
            assert result.agent_result.tool_calls <= 3
            assert result.agent_result.retrieval_attempts <= 1

        print("Human-review default: PASSED")
        print("Execution limits: PASSED")
        print("Automatic routing: DISABLED")

    finally:
        client.close()


if __name__ == "__main__":
    main()
