"""Application des règles de décision métier."""

import math

from serving.schemas import Decision, DecisionThresholds


def make_decision(
    probability: float,
    thresholds: DecisionThresholds,
) -> Decision:
    """Traduit une probabilité de défaut en décision métier."""

    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("La probabilité doit appartenir à [0, 1]")

    if probability < thresholds.accept_below:
        return "accept"

    if probability < thresholds.reject_from:
        return "review"

    return "reject"
