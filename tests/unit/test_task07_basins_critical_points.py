"""TASK-07 failure classes, flux, and independent CP refinement."""

from __future__ import annotations

import numpy as np
import pytest

from paim4c import basins, critical_points, grid, populations


def _tiny_grid() -> grid.CubeGrid:
    return grid.CubeGrid(origin=np.zeros(3), step=np.ones(3), shape=(3, 3, 3))


def test_c09_nonfinite_and_plateau_do_not_fabricate_attractors():
    lattice = _tiny_grid()
    with pytest.raises(basins.PlateauError):
        basins.assign_basins(lattice, np.ones(lattice.npts))

    classified = basins.assign_basins(
        lattice, np.ones(lattice.npts), plateau_policy="unresolved"
    )
    assert classified.maxima.size == 0
    assert classified.plateau_roots.size == 27
    assert np.all(classified.labels == -1)

    values = -np.sum((lattice.points() - 1.0) ** 2, axis=1)
    values[0] = np.nan
    with pytest.raises(basins.NonFiniteFieldError):
        basins.assign_basins(lattice, values)


def test_negative_basin_field_is_preserved_and_attractor_is_explicit():
    lattice = _tiny_grid()
    values = -10.0 - np.sum((lattice.points() - 1.0) ** 2, axis=1)
    result = basins.assign_basins(lattice, values)
    assert result.maxima.tolist() == [13]
    assert np.array_equal(result.attractor_positions, [[1.0, 1.0, 1.0]])
    assert result.attractor_values.tolist() == [-10.0]
    assert values.min() < 0.0


def test_ascent_failure_classes_remain_unresolved_and_report_candidates():
    starts = np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    attractors = np.array([[0.0, 0.0, 0.0]])

    def flat(points):
        return np.ones(points.shape[0]), np.zeros_like(points)

    result = basins.assign_by_ascent(
        flat, starts, attractors, capture=0.1, max_steps=2
    )
    assert np.all(result.labels == -1)
    assert result.status_counts["flat"] == 2
    assert result.candidate_attractors.shape == (2, 3)

    def underflow_tail(points):
        return np.zeros(points.shape[0]), np.zeros_like(points)

    tail = basins.assign_by_ascent(
        underflow_tail, starts, attractors, capture=0.1, max_steps=2
    )
    assert tail.status_counts["flat"] == 2
    assert tail.candidate_attractors.shape == (0, 3)

    def nonfinite(points):
        return np.full(points.shape[0], np.nan), np.full_like(points, np.nan)

    bad = basins.assign_by_ascent(
        nonfinite, starts, attractors, capture=0.1, max_steps=2
    )
    assert bad.status_counts["nonfinite"] == 2
    assert np.all(bad.labels == -1)


def test_ascent_resolves_monotonic_quadratic_paths():
    target = np.array([[0.0, 0.0, 0.0]])
    starts = np.array([[1.0, 0.0, 0.0], [-0.3, 0.4, 0.0]])

    def quadratic(points):
        return -np.sum(points**2, axis=1), -2.0 * points

    result = basins.assign_by_ascent(
        quadratic,
        starts,
        target,
        step=0.1,
        capture=0.05,
        max_steps=50,
    )
    assert np.all(result.labels == 0)
    assert result.status_counts["captured"] == 2
    assert result.candidate_attractors.size == 0


def test_unresolved_electron_weight_is_gated_and_wrong_partition_is_invalid():
    lattice = _tiny_grid()
    plateau = basins.assign_basins(
        lattice, np.ones(lattice.npts), plateau_policy="unresolved"
    )
    with pytest.raises(populations.UnresolvedChargeError) as unresolved:
        populations.basin_populations(
            lattice,
            np.ones(lattice.npts),
            plateau,
            np.array([[1.0, 1.0, 1.0]]),
            1,
            enforce_geometry=False,
        )
    assert unresolved.value.report.unresolved_charge == 27.0

    wrong = basins.BasinResult(
        labels=np.zeros(lattice.npts, dtype=np.int64), maxima=np.array([0])
    )
    with pytest.raises(populations.InvalidPartitionError):
        populations.basin_populations(
            lattice,
            np.ones(lattice.npts) / 27.0,
            wrong,
            np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]),
            1,
        )


def test_surface_flux_zero_plane_and_degenerate_denominator():
    mesh = basins.SurfaceMesh(
        vertices=np.array(
            [
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
            ]
        ),
        triangles=np.array([[0, 1, 2], [0, 2, 3]]),
    )

    def tangent(points):
        return points[:, 0], np.tile([1.0, 0.0, 0.0], (points.shape[0], 1))

    report = basins.surface_flux(mesh, tangent)
    assert report.eta_rms == 0.0
    assert report.denominator == pytest.approx(4.0)

    def zero(points):
        return np.zeros(points.shape[0]), np.zeros_like(points)

    with pytest.raises(basins.DegenerateSurfaceError):
        basins.surface_flux(mesh, zero)


def test_axisymmetric_surface_and_flux_for_manufactured_bond_field():
    def bond(points):
        values = -(points[:, 0] ** 2) - points[:, 1] ** 2 + points[:, 2] ** 2
        gradients = np.column_stack(
            (-2.0 * points[:, 0], -2.0 * points[:, 1], 2.0 * points[:, 2])
        )
        return values, gradients

    surface = basins.trace_axisymmetric_surface(
        bond,
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        radial_extent=2.0,
        radial_step=0.02,
    )
    assert np.max(np.abs(surface.axial_offsets)) == 0.0
    report = basins.axisymmetric_surface_flux(surface, bond)
    assert report.eta_rms == 0.0
    assert (
        basins.axisymmetric_surface_mesh(
            surface, angular_points=16
        ).triangles.size
        > 0
    )


def test_axis_and_3d_critical_point_records_are_independent_and_complete():
    def bond(points):
        values = -(points[:, 0] ** 2) - points[:, 1] ** 2 + points[:, 2] ** 2
        gradients = np.column_stack(
            (-2.0 * points[:, 0], -2.0 * points[:, 1], 2.0 * points[:, 2])
        )
        return values, gradients

    axis = critical_points.refine_axis_root(
        bond,
        np.zeros(3),
        np.array([0.0, 0.0, 1.0]),
        (-0.2, 0.3),
    )
    assert axis.classification == "bond_(3,-1)"
    assert axis.gradient_norm <= 1e-10
    assert axis.uncertainty <= 1e-9
    assert np.allclose(axis.hessian_eigenvalues, [-2.0, -2.0, 2.0], atol=1e-10)

    refined = critical_points.refine_critical_point(
        bond, np.array([0.1, -0.05, 0.08])
    )
    assert refined.classification == "bond_(3,-1)"
    assert np.linalg.norm(refined.coordinates) <= 1e-9
    assert refined.gradient_norm <= 1e-9

    lattice = grid.CubeGrid(
        origin=np.array([-0.2, -0.2, -0.2]),
        step=np.array([0.1, 0.1, 0.1]),
        shape=(5, 5, 5),
    )
    _, gradients = bond(lattice.points())
    seeds = critical_points.grid_candidate_seeds(lattice, gradients)
    records = critical_points.search_critical_points(bond, seeds)
    assert len(records) == 1
