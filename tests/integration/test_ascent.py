"""Grid-free ascent populations vs the grid methods (HCl).

The analytic-ascent partition is the lattice-free reference
(converged value H = 0.7336 at level 3, 0.7325 at level 5, i.e.
0.733(1) for this basis/geometry). On-grid carries a persistent
-0.015 e lattice bias; near-grid converges toward the reference with
grid refinement.
"""

from __future__ import annotations

from paim4c import basins, fields, grid, populations, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def test_ascent_populations_reference(hcl_ascent_report):
    rep = hcl_ascent_report
    assert abs(rep.recovery - 1.0) <= 1e-6
    assert not rep.uncertainty.estimated
    assert not rep.recovery_diagnostics.passes_99_9
    assert rep.unresolved_charge <= 1e-6 * 18
    assert rep.convergence is not None
    assert rep.convergence.step_population_delta.shape == (2,)
    assert rep.convergence.capture_population_delta.shape == (2,)
    assert rep.status_counts is not None
    assert rep.status_counts["nonfinite"] == 0
    assert rep.nonnuclear_attractors.shape == (0, 3)
    assert 0.728 <= rep.populations[0] <= 0.739
    assert 17.26 <= rep.populations[1] <= 17.28


def test_neargrid_approaches_ascent_reference(
    hcl_mol, hcl_dhf, hcl_ascent_report
):
    ref = hcl_ascent_report.populations[0]

    def rho_dirac(coords):
        return fields.rho_dirac(
            hcl_dhf, coords, small_basis_convention=PHYSICAL
        )

    errs = {}
    for name, fn in (
        ("ongrid", basins.assign_basins),
        ("neargrid", basins.assign_basins_neargrid),
    ):
        g = grid.CubeGrid.around(
            hcl_mol.atom_coords(),
            margin=6.5,
            spacing=0.10,
            align=hcl_mol.atom_coords()[0],
        )
        phi = fields.phi_md(hcl_dhf, g.points())
        rep = populations.quadrature_populations(
            hcl_mol, g, fn(g, phi), rho_dirac, hcl_mol.nelectron
        )
        errs[name] = abs(rep.populations[0] - ref)
    assert errs["neargrid"] < errs["ongrid"]
