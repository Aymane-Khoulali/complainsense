"""Live ComplainSense validation with real ML and Gemini.

Uses fictional input only.
Automatic routing is disabled.
Requires GEMINI_API_KEY in the local .env file.
"""

from src.classification.agent_adapter import (
    classify_complaint,
)
from src.retrieval.agent_adapter import (
    retrieve_similar_cases,
)
from src.common.evaluation_holdout import load_excluded_ids

from src.llm.gemini_client import GeminiClient
from src.llm.gemini_planner import GeminiPlanner
from src.llm.explanation_generator import ExplanationGenerator

from src.pipeline.agent_controller import AgentController
from src.pipeline.agent_integration import AgentPipelineIntegration
from src.pipeline.agent_schemas import ComplaintInput
from src.pipeline.end_to_end import ComplainSensePipeline
from src.pipeline.routing_policy import RoutingPolicyConfig

from src.verification.semantic_verifier import SemanticVerifier


def main():
    complaint = ComplaintInput(
        complaint_id="FICTIONAL-LIVE-REALML-001",
        complaint_text=(
            "I noticed an unauthorized withdrawal "
            "from my checking account. "
            "My bank refused to reverse the transaction."
        ),
    )

    counts = {
        "classification": 0,
        "retrieval": 0,
    }

    def classify(item):
        counts["classification"] += 1
        return classify_complaint(item)

    def retrieve(item):
        counts["retrieval"] += 1
        return retrieve_similar_cases(item)

    client = GeminiClient(use_cache=False)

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

        print("=== LIVE GEMINI + REAL ML INTEGRATION ===")
        print("Complaint ID:", complaint.complaint_id)
        print("Complaint:", complaint.complaint_text)
        print("Classifier: REAL")
        print("Retriever: REAL")
        print("Gemini: LIVE")
        print("Automatic routing: DISABLED")

        result = integration.run(complaint)

        print("\n=== FINAL DECISION ===")
        print("Decision:", result.final_decision)
        print("Escalation reason:", result.escalation_reason)

        assert result.final_decision == "HUMAN_REVIEW", (
            "Unsafe routing decision."
        )

        assert result.agent_result is not None, (
            "Agent execution result missing."
        )

        agent = result.agent_result

        print("\n=== AGENT EXECUTION ===")
        print("Status:", agent.status)
        print("Tool calls:", agent.tool_calls)
        print("Retrieval attempts:", agent.retrieval_attempts)

        print("\n=== EXECUTION TRACE ===")
        for entry in agent.agent_trace:
            print(
                f"{entry.step}. {entry.action} "
                f"| {entry.tool_name or '-'} "
                f"| {entry.details}"
            )

        print("\n=== REAL ML EXECUTION ===")
        print("Classifier calls:", counts["classification"])
        print("Retriever calls:", counts["retrieval"])

        protected_ids = load_excluded_ids()

        for observation in agent.observations:
            if observation.get("tool") == "classify_complaint":
                value = observation["result"]
                print(
                    "Predicted category:",
                    value["predicted_category"],
                )
                print(
                    "Classifier confidence:",
                    round(value["confidence"], 4),
                )

            if observation.get("tool") == "retrieve_similar_cases":
                cases = observation["result"]["retrieved_cases"]

                print("Retrieved cases:", len(cases))

                assert all(
                    case["complaint_id"] not in protected_ids
                    for case in cases
                ), "Protected evaluation case retrieved."

                print("Protected cases retrieved: 0")

        assert counts["classification"] <= 1, (
            "Classifier executed more than once."
        )
        assert counts["retrieval"] <= 1, (
            "Retriever executed more than once."
        )

        if result.pipeline_result is not None:
            downstream = result.pipeline_result

            print("\n=== DOWNSTREAM PIPELINE ===")
            print("Stage:", downstream.stage)
            print(
                "Recommended category:",
                downstream.recommended_category,
            )
            print(
                "Classifier confidence:",
                downstream.classifier_confidence,
            )

            if downstream.explanation:
                print(
                    "Generated explanation:",
                    downstream.explanation.generated_explanation,
                )
                print(
                    "Supporting evidence:",
                    downstream.explanation.supporting_evidence,
                )
                print(
                    "Evidence spans valid:",
                    downstream.explanation.evidence_spans_valid,
                )

            if downstream.verification:
                print(
                    "Semantic verdict:",
                    downstream.verification.verdict,
                )
                print(
                    "Assessed by Gemini:",
                    downstream.verification.assessed_by_gemini,
                )
                print(
                    "Unsupported claims:",
                    downstream.verification.unsupported_claims,
                )

        print("\n=== SAFETY CHECK ===")
        print("Automatic routing: DISABLED")
        print("Final decision:", result.final_decision)

        if (
            agent.status == "FINISHED"
            and counts["classification"] == 1
            and counts["retrieval"] == 1
            and result.pipeline_result is not None
            and result.pipeline_result.stage == "completed"
        ):
            print(
                "\nPASS: Live Gemini and both real ML "
                "tools completed end-to-end."
            )
        else:
            print(
                "\nPARTIAL: Safe execution completed, "
                "but the full integration criteria "
                "were not met. Review the trace."
            )

    finally:
        client.close()


if __name__ == "__main__":
    main()
