"""Reproducible experiment configurations for ComplainSense.

Configuration only: no Gemini calls, model loading, or dataset access.

All experiment variants must be evaluated using the same
frozen dataset and scoring implementation.
"""

from dataclasses import dataclass
from typing import Literal


VariantName = Literal[
    "non_agent_baseline",
    "full_agent",
    "no_retrieval",
]


@dataclass(frozen=True)
class ExperimentConfig:
    name: VariantName
    use_agent: bool
    use_retrieval: bool

    def __post_init__(self) -> None:
        expected = {
            "non_agent_baseline": (False, False),
            "full_agent": (True, True),
            "no_retrieval": (True, False),
        }

        if self.name not in expected:
            raise ValueError("Unknown experiment variant.")

        actual = (self.use_agent, self.use_retrieval)

        if actual != expected[self.name]:
            raise ValueError(
                f"Inconsistent configuration for {self.name}."
            )


def standard_experiment_configs() -> tuple[
    ExperimentConfig,
    ExperimentConfig,
    ExperimentConfig,
]:
    """Return the predefined, immutable comparison variants."""

    return (
        ExperimentConfig(
            name="non_agent_baseline",
            use_agent=False,
            use_retrieval=False,
        ),
        ExperimentConfig(
            name="full_agent",
            use_agent=True,
            use_retrieval=True,
        ),
        ExperimentConfig(
            name="no_retrieval",
            use_agent=True,
            use_retrieval=False,
        ),
    )
