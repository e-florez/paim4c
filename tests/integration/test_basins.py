"""Contract tests T2/T5 (smoke scale): basins and charge recovery.

HCl/unc-cc-pvdz at DHF. Basins come from a 0.14 Bohr cube of phi^MD;
populations integrate rho^D on a molecular quadrature with basin
membership from the cube (raw voxel sums cannot integrate the Cl core
cusp; measured error ~ +1.9 e at this spacing). The full T2 gate
(successive refinement) is a slow study run outside CI.

Measured far-tail negativity of phi^MD (dossier F3): phi^MD < 0 occurs
only where rho^D <~ 5e-5 (worst case observed: phi ~ -8e-9 at
rho ~ 4e-5, ~4 Bohr behind H); the positivity assertion therefore uses
a 1e-3 density floor.
"""

from __future__ import annotations

import numpy as np

from paim4c import basins, cube, fields, grid, populations, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def _hcl_grid(mol, spacing):
    return grid.CubeGrid.around(
        mol.atom_coords(),
        margin=6.5,
        spacing=spacing,
        align=mol.atom_coords()[0],
    )


def test_t5_basins_and_recovery_hcl(hcl_mol, hcl_dhf):
    g = _hcl_grid(hcl_mol, 0.14)
    pts = g.points()
    f = fields.dirac_fields(hcl_dhf, pts, small_basis_convention=PHYSICAL)
    res = basins.assign_basins(g, f.phi_md)

    def rho_dirac(coords):
        return fields.rho_dirac(
            hcl_dhf, coords, small_basis_convention=PHYSICAL
        )

    report = populations.quadrature_populations(
        hcl_mol, g, res, rho_dirac, hcl_mol.nelectron
    )
    assert report.populations.shape == (2,)
    assert 0.999 <= report.recovery <= 1.001
    assert report.out_of_domain_charge <= 1e-6 * hcl_mol.nelectron
    assert not report.uncertainty.estimated
    assert not report.recovery_diagnostics.passes_99_9
    assert 0.4 <= report.populations[0] <= 1.1
    assert 16.9 <= report.populations[1] <= 17.7


def test_t5_phi_md_positive_where_dense(hcl_mol, hcl_dhf):
    g = _hcl_grid(hcl_mol, 0.25)
    pts = g.points()
    f = fields.dirac_fields(hcl_dhf, pts, small_basis_convention=PHYSICAL)
    dense = f.rho_dirac > 1e-3
    assert np.all(f.phi_md[dense] > 0)
    tail_neg = (f.rho_dirac > 5e-4) & (f.phi_md <= 0)
    assert not tail_neg.any()


def test_cube_roundtrip(tmp_path, hf_mol, hf_dhf):
    g = grid.CubeGrid.around(hf_mol.atom_coords(), margin=3.0, spacing=0.5)
    pts = g.points()
    f = fields.dirac_fields(hf_dhf, pts, small_basis_convention=PHYSICAL)
    path = tmp_path / "phi_md.cube"
    cube.write_cube(
        path,
        g,
        f.phi_md,
        hf_mol.atom_charges(),
        hf_mol.atom_coords(),
        field_name="phi_md",
        record=f.provenance,
        small_basis=f.small_basis,
    )
    artifact = cube.read_cube(
        path, expected_record=f.provenance, expected_field_name="phi_md"
    )
    assert artifact.grid.shape == g.shape
    assert np.allclose(
        artifact.values, f.phi_md, atol=1e-14 * np.abs(f.phi_md).max()
    )
    assert np.array_equal(artifact.charges, hf_mol.atom_charges())
