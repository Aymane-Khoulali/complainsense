"""Connect the real ComplainSense classifier to the Gemini agent.

The controller passes one ComplaintInput object.
The adapter returns the shared ClassificationResult schema.
"""

from src.classification.predict import predict_complaint


def classify_complaint(complaint):
    """Classify a complaint using the trained Logistic Regression model."""

    from src.pipeline.agent_schemas import (
        ClassificationResult,
        ComplaintInput,
    )

    if not isinstance(complaint, ComplaintInput):
        raise TypeError(
            "Expected a ComplaintInput instance."
        )

    result = predict_complaint(complaint.complaint_text)

    return ClassificationResult(**result)
