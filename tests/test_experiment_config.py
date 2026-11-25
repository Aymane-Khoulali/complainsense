"""Tests for predefined ComplainSense experiment variants."""

from dataclasses import FrozenInstanceError

import pytest

from src.evaluation.experiment_config import (
    ExperimentConfig,
    standard_experiment_configs,
)


def test_three_standard_variants():
    configs = standard_experiment_configs()

    assert [config.name for config in configs] == [
        "non_agent_baseline",
        "full_agent",
        "no_retrieval",
    ]


def test_non_agent_baseline():
    config = standard_experiment_configs()[0]

    assert config.use_agent is False
    assert config.use_retrieval is False


def test_full_agent():
    config = standard_experiment_configs()[1]

    assert config.use_agent is True
    assert config.use_retrieval is True


def test_no_retrieval_ablation():
    config = standard_experiment_configs()[2]

    assert config.use_agent is True
    assert config.use_retrieval is False


def test_inconsistent_variant_rejected():
    with pytest.raises(ValueError):
        ExperimentConfig(
            name="no_retrieval",
            use_agent=True,
            use_retrieval=True,
        )


def test_configurations_are_immutable():
    config = standard_experiment_configs()[1]

    with pytest.raises(FrozenInstanceError):
        config.use_retrieval = False
