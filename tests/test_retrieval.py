"""Tests for the ComplainSense semantic retriever."""

import importlib.util

import pytest

from src.common.evaluation_holdout import load_excluded_ids
from src.retrieval.search import (
    load_retrieval_index,
    retrieve_similar,
)
from src.retrieval.agent_adapter import retrieve_similar_cases


QUERY = (
    "My checking account was charged an unexpected overdraft fee."
)


def test_retrieval_index_is_valid():
    _, embeddings, cases = load_retrieval_index()

    assert embeddings.shape == (9594, 384)
    assert len(cases) == 9594
    assert cases["complaint_id"].is_unique

    protected = load_excluded_ids()

    assert not set(cases["complaint_id"]) & protected


def test_retrieval_results():
    results = retrieve_similar(QUERY, top_k=5)

    assert len(results) == 5

    scores = [item["similarity_score"] for item in results]

    assert scores == sorted(scores, reverse=True)

    protected = load_excluded_ids()

    for item in results:
        assert item["complaint_id"] not in protected
        assert -1 <= item["similarity_score"] <= 1
        assert item["supporting_excerpt"].strip()


def test_retrieval_excludes_query_id():
    baseline = retrieve_similar(QUERY, top_k=6)
    excluded = baseline[0]["complaint_id"]

    results = retrieve_similar(QUERY, top_k=5, exclude_id=excluded)

    assert [item["complaint_id"] for item in results] == [
        item["complaint_id"] for item in baseline[1:]
    ]


@pytest.mark.parametrize(
    "invalid_text",
    ["", "   ", None, 123],
)
def test_invalid_retrieval_text(invalid_text):
    with pytest.raises(ValueError):
        retrieve_similar(invalid_text)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        retrieve_similar(QUERY, top_k=top_k)


def test_retrieval_adapter_matches_shared_schema():
    if importlib.util.find_spec(
        "src.pipeline.agent_schemas"
    ) is None:
        pytest.skip(
            "Shared agent schemas not present on this branch."
        )

    from src.pipeline.agent_schemas import (
        ComplaintInput,
        RetrievalResult,
        RetrievedCase,
    )

    complaint = ComplaintInput(
        complaint_id="TEST-RETRIEVAL-001",
        complaint_text=QUERY,
    )

    result = retrieve_similar_cases(complaint)

    assert isinstance(result, RetrievalResult)
    assert len(result.retrieved_cases) == 5
    assert all(
        isinstance(case, RetrievedCase)
        for case in result.retrieved_cases
    )
