"""Tests des règles de décision métier."""

import pytest

from serving.decision import make_decision
from serving.schemas import DecisionThresholds


@pytest.fixture
def thresholds():
    return DecisionThresholds(
        accept_below=0.18,
        reject_from=0.40,
    )


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "accept"),
        (0.10, "accept"),
        (0.179999, "accept"),
        (0.18, "review"),
        (0.25, "review"),
        (0.399999, "review"),
        (0.40, "reject"),
        (0.80, "reject"),
        (1.0, "reject"),
    ],
)
def test_decision(probability, expected, thresholds):
    assert (
        make_decision(
            probability,
            thresholds,
        )
        == expected
    )


@pytest.mark.parametrize(
    "probability",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_probability(probability, thresholds):
    with pytest.raises(ValueError):
        make_decision(probability, thresholds)


def test_configurable_thresholds():
    thresholds = DecisionThresholds(
        accept_below=0.30,
        reject_from=0.60,
    )

    assert make_decision(0.25, thresholds) == "accept"
    assert make_decision(0.45, thresholds) == "review"
    assert make_decision(0.65, thresholds) == "reject"
