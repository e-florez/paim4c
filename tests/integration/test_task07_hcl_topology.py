"""Live HCl TASK-07 analytic derivatives, CPs, and surface flux."""

from __future__ import annotations

import numpy as np

from paim4c import audit_fields, basins, critical_points, fields, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def _mixed(left, right):
    scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
    return float(np.max(np.abs(left - right) / scale))


def test_rho_dirac_and_audit_gradients_are_analytic(hcl_dhf):
    points = np.array([[0.2, -0.1, 0.7], [-0.3, 0.2, 1.1]])
    evaluators = (
        lambda coords: fields.rho_dirac_gradient(
            hcl_dhf, coords, small_basis_convention=PHYSICAL
        ),
        lambda coords: audit_fields.phi_paim4_gradient(hcl_dhf, coords),
    )
    for evaluator in evaluators:
        _, analytic = evaluator(points)
        numerical = np.empty_like(analytic)
        step = 1e-4
        for axis in range(3):
            displacement = np.zeros(3)
            displacement[axis] = step
            plus, _ = evaluator(points + displacement)
            minus, _ = evaluator(points - displacement)
            numerical[:, axis] = (plus - minus) / (2.0 * step)
        assert _mixed(analytic, numerical) <= 1e-7


def test_hcl_phi_and_rho_critical_points_and_surface_flux(hcl_dhf):
    def phi(coords):
        return fields.phi_md_gradient(hcl_dhf, coords)

    def rho(coords):
        return fields.rho_dirac_gradient(
            hcl_dhf, coords, small_basis_convention=PHYSICAL
        )

    origin = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])
    interval = (0.6, 0.8)

    phi_bracket = critical_points.find_axis_brackets(
        phi, origin, axis, interval, samples=65
    )
    rho_bracket = critical_points.find_axis_brackets(
        rho, origin, axis, interval, samples=65
    )
    assert len(phi_bracket) == len(rho_bracket) == 1
    phi_cp = critical_points.refine_axis_root(
        phi, origin, axis, phi_bracket[0]
    )
    rho_cp = critical_points.refine_axis_root(
        rho, origin, axis, rho_bracket[0]
    )
    for record in (phi_cp, rho_cp):
        assert record.coordinates.shape == (3,)
        assert record.gradient_norm <= 1e-8
        assert record.hessian.shape == (3, 3)
        assert record.hessian_eigenvalues.shape == (3,)
        assert record.uncertainty <= 1e-8
        assert record.classification == "bond_(3,-1)"

    # The fields are refined separately; their observed displacement is not
    # forced to zero or hidden by a shared sampled index.
    displacement = abs(phi_cp.coordinates[2] - rho_cp.coordinates[2])
    assert displacement > phi_cp.uncertainty + rho_cp.uncertainty

    three_dimensional = critical_points.refine_critical_point(
        phi, phi_cp.coordinates + np.array([1e-3, -2e-3, 1e-3])
    )
    assert three_dimensional.classification == "bond_(3,-1)"
    assert (
        np.linalg.norm(three_dimensional.coordinates - phi_cp.coordinates)
        <= 1e-7
    )

    surface = basins.trace_axisymmetric_surface(
        phi,
        phi_cp.coordinates,
        axis,
        radial_extent=3.5,
        radial_step=0.02,
    )
    flux = basins.axisymmetric_surface_flux(surface, phi, angular_samples=12)
    assert flux.denominator > 0.0
    assert flux.eta_rms <= 1e-4
