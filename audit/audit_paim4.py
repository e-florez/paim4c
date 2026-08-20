"""Numerical audit of field formulas in the original PAIM4 implementation.

The external comparison target was ``src/pcube_md.f90`` at revision
``57f0a90``. The original source is not bundled or imported by this script.
Two formula discrepancies against the published equations are quantified
with the independent paim4c implementation:

A. phi assembly: the Fortran uses density-matrix blocks {LL, Ll, ll},
   giving   phi_paim4 = rho_L + Re[Psi^L+ Phi] - Phi+ Phi,
   instead of P2 Eq. (30)'s {Ll, lL, ll}:
             phi_md    = 2 Re[Psi^L+ Phi] - Phi+ Phi.
   Difference: Re[Psi^L+ (Psi^L - Phi)], a smooth O(c^-2) field.

B. rho^D small-small term: the Fortran sums |d_k Phi|^2/(4c^2) over
   Cartesian derivatives, omitting the spin cross term of
   |(sigma.grad) Phi|^2/(4c^2); the omission is a divergence-form
   field (integrates to ~0 globally, not over basins).

For each: field-level deviation, axial critical-point shift, and the
impact on basin populations (basins built from each phi variant;
rho^D integrated by molecular quadrature).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from pyscf import dft, gto

from paim4c import (
    audit_fields,
    basins,
    dhf,
    fields,
    grid,
    populations,
    raw_fields,
)


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def axis_extrema(mf, z_lo, z_hi, n=4001, which="phi_md"):
    z = np.linspace(z_lo, z_hi, n)
    pts = np.zeros((n, 3))
    pts[:, 2] = z
    primary = fields.dirac_fields(mf, pts, small_basis_convention=PHYSICAL)
    if which == "phi_paim4":
        audit = audit_fields.evaluate_paim4_audit_fields(
            mf, pts, small_basis_convention=PHYSICAL
        )
        v = audit.phi_paim4
    else:
        v = getattr(primary, which)
    dv = np.diff(v)
    sign_flips = np.nonzero(np.sign(dv[1:]) != np.sign(dv[:-1]))[0] + 1
    return [(z[i], v[i]) for i in sign_flips]


def audit_molecule(name, atom, basis, spacing=0.14, margin=5.5):
    print(f"\n================ {name} ================")
    mol = gto.M(atom=atom, basis=basis, unit="Bohr", verbose=0)
    t0 = time.time()
    mf = dhf.run_dhf(mol, conv_tol=1e-9)
    print(
        f"DHF E = {mf.e_tot:.8f}  ({time.time() - t0:.0f}s), "
        f"nao_2c = {mol.nao_2c()}"
    )

    g = grid.CubeGrid.around(
        mol.atom_coords(),
        margin=margin,
        spacing=spacing,
        align=mol.atom_coords()[0],
    )
    pts = g.points()
    f = fields.dirac_fields(mf, pts, small_basis_convention=PHYSICAL)
    audit = audit_fields.evaluate_paim4_audit_fields(
        mf, pts, small_basis_convention=PHYSICAL
    )

    print("\n-- A. phi assembly discrepancy --")
    d = f.phi_md - audit.phi_paim4
    i = np.abs(d).argmax()
    print(
        f"max|phi_md - phi_paim4| = {np.abs(d).max():.3e} "
        f"at {pts[i]} (phi_md there {f.phi_md[i]:.3e})"
    )
    bond = (
        (pts[:, 2] > 0.3)
        & (pts[:, 2] < mol.atom_coords()[1, 2])
        & (np.abs(pts[:, 0]) < 0.1)
        & (np.abs(pts[:, 1]) < 0.1)
    )
    if bond.any():
        rel = np.abs(d[bond] / f.phi_md[bond]).max()
        print(f"max relative deviation in bond region: {rel:.3e}")

    zb = mol.atom_coords()[1, 2]
    ext_md = axis_extrema(mf, 0.05, zb - 0.05, which="phi_md")
    ext_p4 = axis_extrema(mf, 0.05, zb - 0.05, which="phi_paim4")
    ext_rd = axis_extrema(mf, 0.05, zb - 0.05, which="rho_dirac")
    print("axial extrema (z, value):")
    print("  phi_md   :", [(round(z, 5), round(v, 6)) for z, v in ext_md])
    print("  phi_paim4:", [(round(z, 5), round(v, 6)) for z, v in ext_p4])
    print("  rho_dirac:", [(round(z, 5), round(v, 6)) for z, v in ext_rd])

    def rho_dirac_fn(coords):
        return fields.rho_dirac(mf, coords, small_basis_convention=PHYSICAL)

    def rho_paim4_fn(coords):
        ff = fields.dirac_fields(mf, coords, small_basis_convention=PHYSICAL)
        aa = audit_fields.evaluate_paim4_audit_fields(
            mf, coords, small_basis_convention=PHYSICAL
        )
        return ff.rho_large + aa.rho_ss_nospin

    res_md = basins.assign_basins(g, f.phi_md)
    res_p4 = basins.assign_basins(g, audit.phi_paim4)
    rep_md = populations.quadrature_populations(
        mol, g, res_md, rho_dirac_fn, mol.nelectron
    )
    rep_p4 = populations.quadrature_populations(
        mol, g, res_p4, rho_dirac_fn, mol.nelectron
    )
    print("populations (rho_dirac integrated):")
    print(
        f"  basins from phi_md   : {np.round(rep_md.populations, 5)}"
        f"  recovery {rep_md.recovery:.6f}"
    )
    print(
        f"  basins from phi_paim4: {np.round(rep_p4.populations, 5)}"
        f"  recovery {rep_p4.recovery:.6f}"
    )
    print(
        f"  population shift from wrong phi: "
        f"{np.round(rep_p4.populations - rep_md.populations, 5)}"
    )

    print("\n-- B. rho^D small-small spin term --")
    ds = f.rho_small - audit.rho_ss_nospin
    j = np.abs(ds).argmax()
    print(
        f"max|rho_ss - rho_ss_nospin| = {np.abs(ds).max():.3e} "
        f"at {pts[j]} (rho_small there {f.rho_small[j]:.3e})"
    )
    grids = dft.gen_grid.Grids(mol)
    grids.level = 3
    grids.build()
    fq = fields.dirac_fields(mf, grids.coords, small_basis_convention=PHYSICAL)
    aq = audit_fields.evaluate_paim4_audit_fields(
        mf, grids.coords, small_basis_convention=PHYSICAL
    )
    glob = float(np.dot(grids.weights, fq.rho_small - aq.rho_ss_nospin))
    print(
        f"global integral of the omitted term: {glob:.3e} "
        "(divergence: ~0 expected)"
    )
    rep_true = populations.quadrature_populations(
        mol, g, res_md, rho_dirac_fn, mol.nelectron
    )
    rep_nosp = populations.quadrature_populations(
        mol, g, res_md, rho_paim4_fn, mol.nelectron
    )
    print("populations, same basins (phi_md), two rho variants:")
    print(f"  true rho_dirac : {np.round(rep_true.populations, 5)}")
    print(f"  PAIM4 rho (A6) : {np.round(rep_nosp.populations, 5)}")
    print(
        f"  per-basin shift: "
        f"{np.round(rep_nosp.populations - rep_true.populations, 6)}"
    )


if __name__ == "__main__":
    audit_molecule(
        "HCl (unc-cc-pvdz, c = c0)", "H 0 0 0; Cl 0 0 2.4086", "unc-cc-pvdz"
    )
    if "--with-hbr" in sys.argv:
        audit_molecule(
            "HBr (unc-cc-pvdz, c = c0)",
            "H 0 0 0; Br 0 0 2.673",
            "unc-cc-pvdz",
            spacing=0.16,
            margin=5.5,
        )
