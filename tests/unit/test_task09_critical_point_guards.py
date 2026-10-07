"""TASK-09 guards on critical-point refinement and classification."""

from __future__ import annotations

import numpy as np
import pytest

from paim4c import critical_points


# Incommensurate high frequencies make the gradient noise a deterministic
# function of position, independent of the number or order of evaluations.
_NOISE_FREQUENCIES = np.array(
    [[7.3e4, -5.1e4, 9.7e4], [-6.7e4, 8.9e4, 4.3e4], [5.9e4, 6.1e4, -8.3e4]]
)


def _bond(points):
    values = -(points[:, 0] ** 2) - points[:, 1] ** 2 + points[:, 2] ** 2
    gradients = np.column_stack(
        (-2.0 * points[:, 0], -2.0 * points[:, 1], 2.0 * points[:, 2])
    )
    return values, gradients


def test_axis_routines_leave_caller_direction_unchanged():
    direction = np.array([0.0, 0.0, 2.0])
    brackets = critical_points.find_axis_brackets(
        _bond, np.zeros(3), direction, (-0.2, 0.3), samples=8
    )
    assert direction.tolist() == [0.0, 0.0, 2.0]

    record = critical_points.refine_axis_root(
        _bond, np.zeros(3), direction, brackets[0]
    )
    assert direction.tolist() == [0.0, 0.0, 2.0]
    assert record.classification == "bond_(3,-1)"


def _noisy_flat(points):
    values = points[:, 0] ** 2 + points[:, 1] ** 2
    gradients = np.column_stack(
        (2.0 * points[:, 0], 2.0 * points[:, 1], np.zeros(len(points)))
    )
    noise = 1e-11 * np.sin(points @ _NOISE_FREQUENCIES + 0.3)
    return values, gradients + noise


def _soft_maximum(points):
    x, y, z = points.T
    values = -(x**2) - y**2 - 1e-9 * z**2 - z**4
    gradients = np.column_stack((-2.0 * x, -2.0 * y, -2e-9 * z - 4.0 * z**3))
    return values, gradients


def _quadratic(curvatures):
    weights = np.asarray(curvatures, dtype=float)

    def field(points):
        return points**2 @ weights, 2.0 * points * weights

    return field


def test_noisy_flat_direction_is_degenerate_not_ring():
    record = critical_points.refine_axis_root(
        _noisy_flat, np.zeros(3), np.array([1.0, 0.0, 0.0]), (-0.2, 0.3)
    )
    flat = np.min(np.abs(record.hessian_eigenvalues))
    assert 0.0 < flat <= 10.0 * record.hessian_uncertainty
    assert record.rank == 2
    assert record.classification == "degenerate_(2,+2)"


def test_unresolved_small_curvature_is_degenerate_not_attractor():
    record = critical_points.refine_critical_point(_soft_maximum, np.zeros(3))
    assert np.allclose(record.hessian_eigenvalues, [-2.0, -2.0, -2e-9])
    assert record.hessian_uncertainty > 1e-9
    assert record.classification == "degenerate_(2,-2)"


@pytest.mark.parametrize(
    ("curvatures", "expected", "signature"),
    [
        ((1.0, 1.0, -1.0), "ring_(3,+1)", 1),
        ((1.0, 0.5, 2.0), "cage_(3,+3)", 3),
    ],
)
def test_ring_and_cage_quadratics_classify_exactly(
    curvatures, expected, signature
):
    record = critical_points.refine_critical_point(
        _quadratic(curvatures), np.array([0.07, -0.04, 0.05])
    )
    assert record.classification == expected
    assert (record.rank, record.signature) == (3, signature)
    assert np.linalg.norm(record.coordinates) <= 1e-12
    assert np.allclose(
        record.hessian_eigenvalues, np.sort(2.0 * np.array(curvatures))
    )


def test_hessian_error_factor_is_configurable_and_validated():
    def refine(factor):
        return critical_points.refine_axis_root(
            _noisy_flat,
            np.zeros(3),
            np.array([1.0, 0.0, 0.0]),
            (-0.2, 0.3),
            hessian_error_factor=factor,
        ).classification

    # This noise realisation has |lambda| / max_error of about 3, so the
    # bare Weyl factor does not cover it.
    assert refine(3.0) == "ring_(3,+1)"
    assert refine(0.0) == "ring_(3,+1)"
    for factor in (-1.0, np.inf, np.nan):
        with pytest.raises(critical_points.CriticalPointError):
            refine(factor)


@pytest.mark.parametrize("field", [_bond, _soft_maximum])
def test_exact_seed_reports_finite_uncertainty(field):
    record = critical_points.refine_critical_point(
        field, np.zeros(3), minimum_radius=1e-8
    )
    assert record.iterations == 0
    assert record.gradient_norm == 0.0
    assert record.uncertainty == 1e-8


def test_exact_seed_uncertainty_is_infinite_only_for_singular_hessian():
    record = critical_points.refine_critical_point(
        _quadratic((1.0, 1.0, 0.0)), np.zeros(3)
    )
    assert np.any(record.hessian_eigenvalues == 0.0)
    assert record.uncertainty == np.inf
    assert record.classification == "degenerate_(2,+2)"
