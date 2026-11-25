"""Connect the real semantic retriever to the ComplainSense agent."""

from src.retrieval.search import retrieve_similar


def retrieve_similar_cases(complaint):
    """Retrieve historical complaints using real semantic embeddings."""

    from src.pipeline.agent_schemas import (
        ComplaintInput,
        RetrievalResult,
        RetrievedCase,
    )

    if not isinstance(complaint, ComplaintInput):
        raise TypeError("Expected a ComplaintInput instance.")

    results = retrieve_similar(
        text=complaint.complaint_text,
        top_k=5,
        exclude_id=complaint.complaint_id,
    )

    return RetrievalResult(
        retrieved_cases=[
            RetrievedCase(**result)
            for result in results
        ]
    )
