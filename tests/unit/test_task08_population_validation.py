"""TASK-08 recovery, domain, convergence, and uncertainty gates."""

from __future__ import annotations

import numpy as np
import pytest

from paim4c import basins, grid, populations


def _lattice() -> grid.CubeGrid:
    return grid.CubeGrid(origin=np.zeros(3), step=np.ones(3), shape=(3, 3, 3))


def _one_atom_report(total: float, nelectron: int = 10):
    lattice = _lattice()
    result = basins.BasinResult(
        labels=np.zeros(lattice.npts, dtype=np.int64),
        maxima=np.array([13]),
        attractor_positions=np.array([[1.0, 1.0, 1.0]]),
        attractor_values=np.array([1.0]),
    )
    return populations.basin_populations(
        lattice,
        np.full(lattice.npts, total / lattice.npts),
        result,
        np.array([[1.0, 1.0, 1.0]]),
        nelectron,
    )


def _two_atom_report(first: float, nelectron: int = 18):
    lattice = _lattice()
    labels = np.ones(lattice.npts, dtype=np.int64)
    labels[0] = 0
    result = basins.BasinResult(
        labels=labels,
        maxima=np.array([0, 26]),
        attractor_positions=np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]),
        attractor_values=np.array([2.0, 2.0]),
    )
    density = np.full(lattice.npts, (nelectron - first) / 26.0)
    density[0] = first
    return populations.basin_populations(
        lattice,
        density,
        result,
        result.attractor_positions,
        nelectron,
    )


def test_e4_recovery_is_symmetric_and_requires_separate_uncertainty():
    low = _one_atom_report(9.0)
    high = _one_atom_report(11.0)
    assert low.recovery == pytest.approx(0.9)
    assert high.recovery == pytest.approx(0.9)
    assert low.recovery_diagnostics.recovery_percent == pytest.approx(90.0)
    assert not low.recovery_diagnostics.passes_99_9
    assert not low.uncertainty.estimated


def test_recovery_cannot_certify_the_dr20_wrong_partition():
    lattice = _lattice()
    wrong = basins.BasinResult(
        labels=np.zeros(lattice.npts, dtype=np.int64), maxima=np.array([0])
    )
    report = populations.basin_populations(
        lattice,
        np.full(lattice.npts, 1.0 / lattice.npts),
        wrong,
        np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]),
        1,
        enforce_geometry=False,
    )
    report = populations.with_uncertainty(
        report,
        populations.PopulationUncertainty(
            np.zeros(2), np.zeros(2), np.zeros(2)
        ),
        total_uncertainty=0.0,
    )
    assert report.recovery_diagnostics.passes_99_9
    assert not report.valid_partition
    assert report.invalid_reasons


def test_quadrature_outside_cube_is_measured_not_clipped(monkeypatch):
    class FakeMolecule:
        def atom_coords(self):
            return np.array([[0.0, 0.0, 0.0]])

    class FakeGrid:
        def __init__(self, _mol):
            self.level = 0
            self.coords = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
            self.weights = np.array([0.5, 0.5])

        def build(self):
            return self

    monkeypatch.setattr(populations.dft.gen_grid, "Grids", FakeGrid)
    lattice = grid.CubeGrid(
        origin=-np.ones(3), step=np.ones(3), shape=(3, 3, 3)
    )
    result = basins.BasinResult(
        labels=np.zeros(lattice.npts, dtype=np.int64),
        maxima=np.array([13]),
        attractor_positions=np.array([[0.0, 0.0, 0.0]]),
        attractor_values=np.array([1.0]),
    )
    with pytest.raises(populations.OutOfDomainChargeError) as caught:
        populations.quadrature_populations(
            FakeMolecule(), lattice, result, lambda coords: np.ones(2), 1
        )
    assert caught.value.charge == pytest.approx(0.5)

    report = populations.quadrature_populations(
        FakeMolecule(),
        lattice,
        result,
        lambda coords: np.ones(2),
        1,
        enforce_out_of_domain=False,
    )
    assert report.total == pytest.approx(0.5)
    assert report.out_of_domain_charge == pytest.approx(0.5)
    assert report.unresolved_charge == 0.0


def test_nested_cube_grids_share_endpoints_and_coarse_points():
    grids = populations.nested_cube_grids(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.4]]),
        margin=2.0,
        finest_spacing=0.1,
        align=np.zeros(3),
    )
    endpoints = [
        item.origin + item.step * (np.asarray(item.shape) - 1)
        for item in grids
    ]
    assert all(np.array_equal(item.origin, grids[0].origin) for item in grids)
    assert all(np.allclose(endpoint, endpoints[0]) for endpoint in endpoints)
    for coarse, factor in zip(grids[:-1], (4, 2)):
        coarse_indices = np.rint(
            (coarse.points() - grids[-1].origin) / grids[-1].step
        ).astype(int)
        assert np.all(coarse_indices % factor == 0)


def test_axisymmetric_surface_reports_untraced_radial_weight():
    surface = basins.AxisymmetricSurface(
        critical_point=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        radial_basis=np.array([1.0, 0.0, 0.0]),
        radii=np.array([0.0, 1.0, 2.0]),
        axial_offsets=np.zeros(3),
        integration_step=1.0,
    )
    coords = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5], [3.0, 0.0, 0.0]])
    attractors = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    with pytest.raises(populations.OutOfDomainChargeError):
        populations.integrate_axisymmetric_surface(
            surface,
            coords,
            np.array([1.0, 1.0, 0.1]),
            np.ones(3),
            attractors,
            attractors,
            2,
        )
    report = populations.integrate_axisymmetric_surface(
        surface,
        coords,
        np.array([1.0, 1.0, 0.1]),
        np.ones(3),
        attractors,
        attractors,
        2,
        enforce_out_of_domain=False,
    )
    assert np.array_equal(report.populations, [1.0, 1.0])
    assert report.out_of_domain_charge == pytest.approx(0.1)
    fixed = np.tile(np.array([[[-2.0] * 3, [2.0] * 3]]), (3, 1, 1))
    expanding = np.array(
        [
            [[-1.0] * 3, [1.0] * 3],
            [[-1.5] * 3, [1.5] * 3],
            [[-2.0] * 3, [2.0] * 3],
        ]
    )
    validation = populations.validate_population_convergence(
        report,
        spacing_values=np.array([0.4, 0.2, 0.1]),
        spacing_populations=np.tile(report.populations, (3, 1)),
        spacing_domains=fixed,
        domain_values=np.array([1.0, 1.5, 2.0]),
        domain_populations=np.tile(report.populations, (3, 1)),
        domain_totals=np.full(3, report.total),
        domain_bounds=expanding,
        independent_populations=report.populations,
    )
    assert not validation.out_of_domain_converged
    assert not validation.passes


def test_d4_d6_budget_pass_and_c11_nonconvergence():
    final = _two_atom_report(1.0, nelectron=10)
    fixed = np.tile(
        np.array([[[-4.0, -4.0, -4.0], [4.0, 4.0, 4.0]]]),
        (3, 1, 1),
    )
    bounds = np.array(
        [
            [[-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]],
            [[-3.0, -3.0, -3.0], [3.0, 3.0, 3.0]],
            [[-4.0, -4.0, -4.0], [4.0, 4.0, 4.0]],
        ]
    )
    validated = populations.validate_population_convergence(
        final,
        spacing_values=np.array([0.4, 0.2, 0.1]),
        spacing_populations=np.array(
            [[0.9999, 9.0001], [1.00004, 8.99996], [1.0, 9.0]]
        ),
        spacing_domains=fixed,
        domain_values=np.array([2.0, 3.0, 4.0]),
        domain_populations=np.array(
            [[0.9998, 8.9998], [0.99996, 8.99994], [1.0, 9.0]]
        ),
        domain_totals=np.array([9.9996, 9.9999, 10.0]),
        domain_bounds=bounds,
        independent_populations=np.array([1.00002, 8.99998]),
    )
    assert validated.spacing_converged
    assert validated.domain_converged
    assert validated.out_of_domain_converged
    assert validated.budget_converged
    assert validated.recovery_converged
    assert validated.passes
    assert np.all(validated.report.uncertainty.total <= 1e-3)

    c11 = _two_atom_report(0.71871)
    failed = populations.validate_population_convergence(
        c11,
        spacing_values=np.array([0.28, 0.14, 0.07]),
        spacing_populations=np.array(
            [
                [0.71823, 17.28177],
                [0.71332, 17.28668],
                [0.71871, 17.28129],
            ]
        ),
        spacing_domains=fixed,
        domain_values=np.array([4.0, 5.0, 6.0]),
        domain_populations=np.array(
            [[0.71870, 17.28120], [0.71871, 17.28128], [0.71871, 17.28129]]
        ),
        domain_totals=np.array([17.9999, 17.99999, 18.0]),
        domain_bounds=bounds,
        independent_populations=np.array([0.71871, 17.28129]),
    )
    assert failed.spacing_drift[0] == pytest.approx(0.00539)
    assert not failed.spacing_converged
    assert not failed.passes


def test_nonfixed_and_nonnested_sequences_are_rejected():
    report = _one_atom_report(10.0)
    boxes = np.tile(np.array([[[-2.0] * 3, [2.0] * 3]]), (3, 1, 1))
    domains = np.array(
        [
            [[-1.0] * 3, [1.0] * 3],
            [[-2.0] * 3, [2.0] * 3],
            [[-3.0] * 3, [3.0] * 3],
        ]
    )
    kwargs = dict(
        spacing_populations=np.full((3, 1), 10.0),
        spacing_domains=boxes,
        domain_values=np.array([1.0, 2.0, 3.0]),
        domain_populations=np.full((3, 1), 10.0),
        domain_totals=np.full(3, 10.0),
        domain_bounds=domains,
        independent_populations=np.array([10.0]),
    )
    with pytest.raises(populations.PopulationConvergenceError, match="nested"):
        populations.validate_population_convergence(
            report, spacing_values=np.array([0.2, 0.14, 0.1]), **kwargs
        )
    shifted = boxes.copy()
    shifted[1, :, 0] += 0.1
    with pytest.raises(populations.PopulationConvergenceError, match="fixed"):
        populations.validate_population_convergence(
            report,
            spacing_values=np.array([0.4, 0.2, 0.1]),
            **{**kwargs, "spacing_domains": shifted},
        )
