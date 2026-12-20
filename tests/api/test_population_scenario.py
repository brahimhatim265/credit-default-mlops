"""Tests des scénarios de changement de population."""

import pytest

from scripts.simulate_drift import (
    has_high_payment_delay,
    select_population,
)


@pytest.fixture
def records():
    """Construit une population synthétique de 100 clients."""

    result = []

    for index in range(100):
        payload = {
            f"PAY_{number}": 0
            for number in range(1, 7)
        }

        if index < 40:
            payload["PAY_1"] = 3

        result.append(
            (
                index,
                payload,
                index % 2,
            )
        )

    return result


def test_high_payment_delay():
    payload = {
        f"PAY_{number}": 0
        for number in range(1, 7)
    }

    assert has_high_payment_delay(payload) is False

    payload["PAY_3"] = 2

    assert has_high_payment_delay(payload) is True


def test_population_target_share(records):
    selected = select_population(
        records,
        size=50,
        high_delay_share=0.60,
        seed=42,
    )

    assert len(selected) == 50

    high_delay_count = sum(
        has_high_payment_delay(payload)
        for _, payload, _ in selected
    )

    assert high_delay_count == 30


def test_population_reproducibility(records):
    first = select_population(
        records,
        size=50,
        high_delay_share=0.60,
        seed=42,
    )

    second = select_population(
        records,
        size=50,
        high_delay_share=0.60,
        seed=42,
    )

    assert first == second


def test_population_no_duplicate_ids(records):
    selected = select_population(
        records,
        size=50,
        high_delay_share=0.60,
        seed=42,
    )

    identifiers = [
        source_id
        for source_id, _, _ in selected
    ]

    assert len(set(identifiers)) == len(identifiers)


def test_population_preserves_features_and_labels(records):
    selected = select_population(
        records,
        size=50,
        high_delay_share=0.60,
        seed=42,
    )

    originals = {
        source_id: (payload, label)
        for source_id, payload, label in records
    }

    for source_id, payload, label in selected:
        assert (
            payload,
            label,
        ) == originals[source_id]


def test_population_insufficient_high_delay(records):
    with pytest.raises(
        ValueError,
        match="retard important",
    ):
        select_population(
            records,
            size=100,
            high_delay_share=0.90,
            seed=42,
        )


@pytest.mark.parametrize(
    "share",
    [-0.1, 1.1, float("nan")],
)
def test_population_invalid_share(records, share):
    with pytest.raises(ValueError):
        select_population(
            records,
            size=50,
            high_delay_share=share,
            seed=42,
        )


def test_population_invalid_size(records):
    with pytest.raises(ValueError):
        select_population(
            records,
            size=150,
            high_delay_share=0.60,
            seed=42,
        )