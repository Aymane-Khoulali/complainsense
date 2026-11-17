"""Live Gemini agent test using fictional complaint data.

The planner calls Gemini.
Classification and retrieval use deterministic mocks.
No real consumer or evaluation data is used.
"""

import json

from src.llm.gemini_client import GeminiClient
from src.llm.gemini_planner import GeminiPlanner
from src.pipeline.agent_controller import AgentController
from src.pipeline.agent_schemas import ComplaintInput
from src.pipeline.mock_tools import (
    MOCK_COMPLAINTS,
    classify_complaint,
    retrieve_similar_cases,
    verify_evidence,
)


def main():
    complaint = ComplaintInput(
        complaint_id="MOCK-BANK-001",
        complaint_text=MOCK_COMPLAINTS["MOCK-BANK-001"],
    )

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

    def verify(item):
        return verify_evidence(
            original_complaint=item.complaint_text,
            generated_explanation="",
            cited_evidence=[],
        )

    tools = {
        "classify_complaint": classify,
        "retrieve_similar_cases": retrieve,
        "verify_evidence": verify,
    }

    client = GeminiClient(use_cache=True)

    try:
        gemini_planner = GeminiPlanner(client)

        planner_calls = 0

        def bounded_planner(item, observations):
            nonlocal planner_calls

            planner_calls += 1

            if planner_calls > 4:
                raise RuntimeError(
                    "Live-test planner request limit reached."
                )

            return gemini_planner(item, observations)

        controller = AgentController(
            planner=bounded_planner,
            tools=tools,
            max_tool_calls=3,
            max_retrieval_attempts=1,
        )

        print("=== COMPLAINSENSE LIVE AGENT TEST ===")
        print("Complaint:", complaint.complaint_text)
        print("Planner: Gemini")
        print("Tools: MOCK ONLY")
        print()

        result = controller.run(complaint)

        print("=== EXECUTION SUMMARY ===")
        print("Status:", result.status)
        print("Tool calls:", result.tool_calls)
        print("Retrieval attempts:", result.retrieval_attempts)
        print("Planner requests:", planner_calls)
        print("Stop reason:", result.stop_reason)

        print("\n=== TOOL OBSERVATIONS ===")
        print(
            json.dumps(
                result.observations,
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\n=== AGENT EXECUTION TRACE ===")

        for entry in result.agent_trace:
            print(
                f"{entry.step}. {entry.action} "
                f"| {entry.tool_name or '-'} "
                f"| {entry.details}"
            )

        print("\n=== SAFETY CHECKS ===")

        assert result.tool_calls <= 3
        assert result.retrieval_attempts <= 1
        assert planner_calls <= 5

        print("Execution limits: PASSED")
        print("Real classifier used: NO")
        print("Real retrieval used: NO")
        print("Final routing performed: NO")

    finally:
        client.close()


if __name__ == "__main__":
    main()
