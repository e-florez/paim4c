"""Reality gate scaled by the summand magnitude of a contraction."""

from __future__ import annotations

import numpy as np
import pytest

from paim4c import raw_fields


def _random_spinors(
    rng: np.random.Generator, npoint: int, nstate: int
) -> tuple[np.ndarray, np.ndarray]:
    shape = (npoint, nstate, 2)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    gradient_shape = (npoint, 3, nstate, 2)
    gradients = rng.normal(size=gradient_shape) + 1j * rng.normal(
        size=gradient_shape
    )
    return values, gradients


def _reference_checked_real(
    values: np.ndarray, *, field_name: str, positive: bool
) -> np.ndarray:
    """The value-scaled gate exactly as it stood before the magnitude."""
    values = np.asarray(values)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{field_name} contains a non-finite value")
    scale = np.maximum(1.0, np.abs(values))
    residual = np.abs(values.imag)
    if np.any(residual > raw_fields.REALITY_TOL * scale):
        normalized = residual / scale
        raise ValueError(
            f"{field_name} imaginary residual exceeds the 5e-13 mixed "
            f"tolerance (maximum {np.max(normalized):.6e})"
        )
    real_values = values.real
    if positive:
        local_scale = np.maximum(1.0, np.abs(real_values))
        limit = -raw_fields.REALITY_TOL * local_scale
        if np.any(real_values < limit):
            margin = np.min(real_values - limit)
            raise ValueError(
                f"{field_name} violates the positivity tolerance "
                f"(minimum margin {margin:.6e})"
            )
    return real_values


def test_summand_scale_accepts_cancelled_roundoff_rejected_by_value_scale():
    values = np.array([[1e-12j, 1.5 + 0.0j, -2.0 + 0.0j]])
    magnitude = np.array([[1e4, 2.0, 3.0]])

    with pytest.raises(ValueError, match="mixed tolerance"):
        raw_fields._checked_real(values, field_name="grad", positive=False)

    accepted = raw_fields._checked_real(
        values, field_name="grad", positive=False, magnitude=magnitude
    )
    assert accepted.tobytes() == values.real.tobytes()

    # The scale is max(1, magnitude): a magnitude below 1 does not relax
    # the absolute floor, and a residual above 5e-13 of the magnitude fails.
    with pytest.raises(ValueError, match="summand magnitude"):
        raw_fields._checked_real(
            values,
            field_name="grad",
            positive=False,
            magnitude=np.array([[0.5, 2.0, 3.0]]),
        )
    with pytest.raises(ValueError, match="summand magnitude"):
        raw_fields._checked_real(
            np.array([[1e-8j, 1.5, -2.0]]),
            field_name="grad",
            positive=False,
            magnitude=magnitude,
        )


def test_missing_conjugate_is_rejected_under_the_summand_scale():
    rng = np.random.default_rng(20261008)
    values, gradients = _random_spinors(rng, npoint=40, nstate=7)
    weights = rng.uniform(0.1, 1.0, size=7)
    magnitude = 2.0 * np.einsum(
        "gais,gis,i->ga", np.abs(gradients), np.abs(values), weights
    )

    correct = np.einsum(
        "gais,gis,i->ga", gradients.conj(), values, weights
    ) + np.einsum("gis,gais,i->ga", values.conj(), gradients, weights)
    accepted = raw_fields._checked_real(
        correct, field_name="grad", positive=False, magnitude=magnitude
    )
    assert accepted.tobytes() == correct.real.tobytes()

    wrong = np.einsum("gais,gis,i->ga", gradients, values, weights) + (
        np.einsum("gis,gais,i->ga", values.conj(), gradients, weights)
    )
    # The error is of the order of the magnitude, not of roundoff.
    assert np.max(np.abs(wrong.imag) / magnitude) > 1e-2
    with pytest.raises(ValueError, match="summand magnitude"):
        raw_fields._checked_real(
            wrong, field_name="grad", positive=False, magnitude=magnitude
        )


@pytest.mark.parametrize("positive", [True, False])
def test_gate_without_magnitude_is_unchanged(positive):
    rng = np.random.default_rng(7)
    scale = np.maximum(1.0, rng.lognormal(sigma=4.0, size=200))
    real = np.abs(rng.normal(size=200)) * scale
    passing = real + 1j * 0.9 * raw_fields.REALITY_TOL * scale
    failing = passing.copy()
    failing[17] += 1j * 0.2 * raw_fields.REALITY_TOL * scale[17]
    negative = passing.copy()
    negative[3] = -1.5 * raw_fields.REALITY_TOL * max(1.0, abs(real[3]))

    for values in (passing, failing, negative):
        try:
            expected = _reference_checked_real(
                values, field_name="rho", positive=positive
            )
        except ValueError as exc:
            message = str(exc)
            for keywords in ({}, {"magnitude": None}):
                with pytest.raises(ValueError) as raised:
                    raw_fields._checked_real(
                        values, field_name="rho", positive=positive, **keywords
                    )
                assert str(raised.value) == message
            continue
        for keywords in ({}, {"magnitude": None}):
            actual = raw_fields._checked_real(
                values, field_name="rho", positive=positive, **keywords
            )
            assert actual.tobytes() == expected.tobytes()


def test_malformed_magnitude_is_rejected():
    values = np.array([[0.5 + 0.0j, 1.0 + 0.0j, 2.0 + 0.0j]])
    for magnitude in (
        np.ones((3,)),
        np.array([[1.0, np.nan, 1.0]]),
        np.array([[1.0, -1.0, 1.0]]),
        np.array([[1.0 + 1.0j, 1.0, 1.0]]),
    ):
        with pytest.raises(ValueError, match="magnitude"):
            raw_fields._checked_real(
                values, field_name="grad", positive=False, magnitude=magnitude
            )
