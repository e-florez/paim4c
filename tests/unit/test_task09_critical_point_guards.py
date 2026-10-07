"""TASK-09 guards on critical-point refinement and classification."""

from __future__ import annotations

import pickle
import re

import numpy as np
import pytest

from paim4c import critical_points


# Incommensurate high frequencies make the gradient noise a deterministic
# function of position, independent of the number or order of evaluations.
_NOISE_FREQUENCIES = np.array(
    [[7.3e4, -5.1e4, 9.7e4], [-6.7e4, 8.9e4, 4.3e4], [5.9e4, 6.1e4, -8.3e4]]
)


_DIATOMIC = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
_BOX = (np.array([-4.0, -4.0, -4.0]), np.array([4.0, 4.0, 5.4]))


def _slater_diatomic(points):
    """Smoothed exp(-2.5 r) promolecule; its BCP is at z = 0.7 by symmetry."""
    values = np.zeros(len(points))
    gradients = np.zeros_like(points)
    for centre in _DIATOMIC:
        offset = points - centre
        distance = np.sqrt(np.sum(offset**2, axis=1) + 1e-2)
        decay = np.exp(-2.5 * distance)
        values += decay
        gradients += (-2.5 * decay / distance)[:, None] * offset
    return values, gradients


def _slater_density(points):
    return _slater_diatomic(points)[0]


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


def test_singular_hessian_gives_infinite_uncertainty_or_rejection():
    field = _quadratic((1.0, 1.0, 0.0))
    record = critical_points.refine_axis_root(
        field, np.zeros(3), np.array([1.0, 0.0, 0.0]), (-0.2, 0.3)
    )
    assert np.any(record.hessian_eigenvalues == 0.0)
    assert record.uncertainty == np.inf
    assert record.classification == "degenerate_(2,+2)"

    # A line of stationary points has no determined position, so the
    # Newton-step criterion rejects it even from an exact seed.
    with pytest.raises(
        critical_points.CriticalPointError, match="singular Hessian"
    ):
        critical_points.refine_critical_point(field, np.zeros(3))


def test_exponential_tail_seed_is_rejected_without_a_floor():
    # On 13c0573 this seed was accepted at z = 10.15 with value 3e-10.
    with pytest.raises(
        critical_points.CriticalPointError, match="max_iterations"
    ) as failure:
        critical_points.refine_critical_point(
            _slater_diatomic, np.array([0.0, 0.0, 1.9])
        )
    # The remaining Newton step stays at 1/a = 0.4 bohr down the tail.
    assert "|H^-1 g|=4.000e-01" in str(failure.value)


def test_tail_seed_is_rejected_by_support_floor_and_bounds():
    seed = np.array([0.0, 0.0, 1.9])
    with pytest.raises(critical_points.CriticalPointError, match="floor"):
        critical_points.refine_critical_point(
            _slater_diatomic, seed, support=_slater_density
        )
    with pytest.raises(critical_points.CriticalPointError, match="bounds"):
        critical_points.refine_critical_point(
            _slater_diatomic, seed, bounds=_BOX
        )


def test_bond_point_is_accepted_with_support_and_bounds():
    record = critical_points.refine_critical_point(
        _slater_diatomic,
        np.array([0.05, -0.03, 0.8]),
        support=_slater_density,
        bounds=_BOX,
    )
    assert record.classification == "bond_(3,-1)"
    assert np.allclose(record.coordinates, [0.0, 0.0, 0.7], atol=1e-9)
    assert record.gradient_norm <= 1e-6 * record.value


def test_support_ratio_tightens_a_loose_gradient_tolerance():
    loose = {"gradient_tolerance": 1.0, "step_tolerance": 1.0}
    seed = np.array([0.0, 0.0, 0.8])
    unguarded = critical_points.refine_critical_point(
        _slater_diatomic, seed, **loose
    )
    assert unguarded.iterations == 0
    guarded = critical_points.refine_critical_point(
        _slater_diatomic, seed, support=_slater_density, **loose
    )
    assert guarded.iterations > 0
    assert guarded.gradient_norm <= 1e-6 * guarded.value


def test_stall_reports_position_and_smallest_curvature():
    def no_root(points):
        x, y, z = points.T
        values = x**3 / 3.0 + 1e-2 * x + y**2 + z**2
        return values, np.column_stack((x**2 + 1e-2, 2.0 * y, 2.0 * z))

    with pytest.raises(
        critical_points.CriticalPointError,
        match=r"stalled at \(.*\) with \|g\|=.*min \|lambda\|=",
    ):
        critical_points.refine_critical_point(
            no_root, np.array([0.5, 0.1, -0.1])
        )


@pytest.mark.parametrize(
    "options",
    [
        {"step_tolerance": 0.0},
        {"gradient_tolerance": np.nan},
        {"support": _slater_density, "support_rtol": 0.0},
        {"support": _slater_density, "support_floor": -1.0},
        {"bounds": (np.zeros(3), np.zeros(3))},
        {"bounds": (np.zeros(2), np.ones(2))},
        {"bounds": (np.array([0.0, 0.0, 1.0]), np.ones(3))},
        {"support": lambda points: np.ones((len(points), 2))},
    ],
)
def test_invalid_acceptance_options_are_rejected(options):
    with pytest.raises(critical_points.CriticalPointError):
        critical_points.refine_critical_point(
            _slater_diatomic, np.array([0.0, 0.0, 0.8]), **options
        )


def _no_root(points):
    x, y, z = points.T
    values = x**3 / 3.0 + 1e-2 * x + y**2 + z**2
    return values, np.column_stack((x**2 + 1e-2, 2.0 * y, 2.0 * z))


def _nan_field(points):
    return np.full(len(points), np.nan), np.zeros_like(points)


def _flat_values(points):
    return np.zeros((len(points), 1)), np.zeros_like(points)


_TAIL = np.array([0.0, 0.0, 1.9])


@pytest.mark.parametrize(
    ("field", "seed", "options", "kind"),
    [
        (_slater_diatomic, _TAIL, {"bounds": _BOX}, "left_bounds"),
        (
            _slater_diatomic,
            _TAIL,
            {"support": _slater_density},
            "below_support_floor",
        ),
        (_slater_diatomic, _TAIL, {}, "max_iterations"),
        (_no_root, np.array([0.5, 0.1, -0.1]), {}, "stalled"),
        (_quadratic((1.0, 1.0, 0.0)), np.zeros(3), {}, "singular_hessian"),
        (_bond, np.zeros(3), {"step_tolerance": 0.0}, "invalid_input"),
        (_bond, np.zeros(2), {}, "invalid_input"),
        (
            _bond,
            np.zeros(3),
            {"bounds": (np.ones(3), np.zeros(3))},
            "invalid_input",
        ),
        (_nan_field, np.zeros(3), {}, "invalid_field"),
        (_flat_values, np.zeros(3), {}, "invalid_field"),
        (
            _bond,
            np.zeros(3),
            {"support": lambda points: np.ones((len(points), 2))},
            "invalid_field",
        ),
    ],
)
def test_each_refinement_failure_path_has_a_kind(field, seed, options, kind):
    with pytest.raises(critical_points.CriticalPointError) as failure:
        critical_points.refine_critical_point(field, seed, **options)
    assert failure.value.kind == kind


def test_failure_kind_keeps_the_exception_contract():
    try:
        critical_points.refine_critical_point(
            _slater_diatomic, _TAIL, bounds=_BOX
        )
    except critical_points.CriticalPointError as exc:
        caught = exc
    assert isinstance(caught, ValueError)
    assert caught.kind == "left_bounds"
    restored = pickle.loads(pickle.dumps(caught))
    assert (restored.kind, str(restored)) == (caught.kind, str(caught))
    assert critical_points.CriticalPointError("bad input").kind == (
        "invalid_input"
    )
    with pytest.raises(ValueError, match="unknown critical-point failure"):
        critical_points.CriticalPointError("x", kind="vacuum")
    assert set(critical_points.BENIGN_FAILURE_KINDS) < set(
        critical_points.FAILURE_KINDS
    )


# A heavy-atom-like maximum: curvature 2 * 5e4 * 1e3 = 1e8 and width 0.02
# bohr at z = 2.673, plus a soft neighbour at the origin that moves the
# maximum off the representable centre, as in HBr.
_HEAVY = np.array([0.0, 0.0, 2.673])
_HEAVY_SEED = _HEAVY + np.array([1e-3, -2e-3, 1e-3])


def _hbr_like(points):
    offset = points - _HEAVY
    steep = 5e4 * np.exp(-1e3 * np.sum(offset**2, axis=1))
    soft = np.exp(-0.5 * np.sum(points**2, axis=1))
    gradients = (-2e3 * steep)[:, None] * offset - soft[:, None] * points
    return steep + soft, gradients


def test_steep_maximum_is_accepted_at_its_resolvable_gradient():
    # On 2228e07 this stalled: |g| cannot fall below about 1e-8 here.
    record = critical_points.refine_critical_point(
        _hbr_like, _HEAVY_SEED, trust_radius=0.05
    )
    assert record.classification == "attractor_(3,-3)"
    assert np.min(np.abs(record.hessian_eigenvalues)) > 9e7
    assert 1e-9 < record.gradient_norm <= 10.0 * 2.2205e-16 * 1e8 * 2.673
    assert record.uncertainty <= 1e-6
    assert np.linalg.norm(record.coordinates - _HEAVY) <= 1e-9


def _stiff_quadratic(points):
    offset = points - _HEAVY
    return -5e7 * np.sum(offset**2, axis=1), -1e8 * offset


@pytest.mark.parametrize(("multiple", "accepted"), [(0.5, True), (1.5, False)])
def test_gradient_floor_bounds_acceptance_with_a_tiny_newton_step(
    multiple, accepted
):
    # With max_iterations=0 only the seed is tested. The floor is
    # 10 * eps * ||H|| * |r| = 10 * eps * 1e8 * 2.673, about 5.9e-7, and
    # the Newton step |H^-1 g| = |g| / 1e8 is below 1e-14 bohr either way.
    floor = 10.0 * np.finfo(float).eps * 1e8 * np.linalg.norm(_HEAVY)
    seed = _HEAVY + np.array([multiple * floor / 1e8, 0.0, 0.0])
    if accepted:
        record = critical_points.refine_critical_point(
            _stiff_quadratic, seed, max_iterations=0
        )
        assert record.gradient_norm > 1e-9
        assert record.classification == "attractor_(3,-3)"
        return
    with pytest.raises(critical_points.CriticalPointError) as failure:
        critical_points.refine_critical_point(
            _stiff_quadratic, seed, max_iterations=0
        )
    assert failure.value.kind == "max_iterations"
    assert re.search(
        r"\|g\|=8\.90\de-07 \(limit 5\.93\de-07\), \|H\^-1 g\|=8\.90\de-15",
        str(failure.value),
    )


def test_gradient_within_floor_is_rejected_when_newton_step_is_large():
    # Stiff x and y raise the floor to about 6e-7, but the soft z direction
    # has no root: |g_z| = 1e-2 * (dz^2 + 1e-6) >= 1e-8 stays within the
    # floor while |H^-1 g| exceeds step_tolerance.
    def no_soft_root(points):
        x, y, dz = (points - _HEAVY).T
        values = -5e7 * (x**2 + y**2) + 1e-2 * (dz**3 / 3.0 + 1e-6 * dz)
        gradients = np.column_stack(
            (-1e8 * x, -1e8 * y, 1e-2 * (dz**2 + 1e-6))
        )
        return values, gradients

    with pytest.raises(critical_points.CriticalPointError) as failure:
        critical_points.refine_critical_point(
            no_soft_root, _HEAVY + np.array([1e-4, 0.0, 1e-3])
        )
    assert failure.value.kind in (
        "stalled",
        "max_iterations",
        "singular_hessian",
    )


def test_gradient_floor_factor_is_validated():
    for factor in (-1.0, np.inf, np.nan):
        with pytest.raises(critical_points.CriticalPointError) as failure:
            critical_points.refine_critical_point(
                _bond, np.zeros(3), gradient_floor_factor=factor
            )
        assert failure.value.kind == "invalid_input"


def _raises_near(centre, error):
    def field(points):
        if np.any(np.linalg.norm(points - centre, axis=1) < 0.05):
            raise error("imaginary residual exceeds the mixed tolerance")
        return _bond(points)

    return field


@pytest.mark.parametrize("error", [ValueError, ZeroDivisionError])
def test_field_exception_becomes_a_chained_invalid_field(error):
    with pytest.raises(critical_points.CriticalPointError) as failure:
        critical_points.refine_critical_point(
            _raises_near(np.zeros(3), error), np.array([0.1, 0.0, 0.0])
        )
    assert failure.value.kind == "invalid_field"
    assert isinstance(failure.value.__cause__, error)
    assert f"field raised {error.__name__}" in str(failure.value)
    assert "centred at (" in str(failure.value)


def test_support_exception_becomes_a_chained_invalid_field():
    def support(points):
        raise ValueError("imaginary residual exceeds the mixed tolerance")

    with pytest.raises(critical_points.CriticalPointError) as failure:
        critical_points.refine_critical_point(
            _bond, np.zeros(3), support=support
        )
    assert failure.value.kind == "invalid_field"
    assert isinstance(failure.value.__cause__, ValueError)
    assert "support raised ValueError at (" in str(failure.value)
