"""HI Table-I row reproduction (dyall-cv3z, the paper's basis).

Loads converged DHF solutions from checkpoints when available (reruns
the SCF otherwise; both c legs are checkpointed), builds phi^MD basins
on a 0.12 Bohr cube, and integrates rho^D by Becke quadrature. The
phi^MD cube of each leg is persisted to .npz so basin re-analysis
(e.g. with a different assignment method) costs no field evaluation.

Paper reference values (JCP 164, 024114, Table I, dyall.cv3z):
  HI  c = c0    : H 1.121   I 52.816
  HI  c = 15 c0 : H 1.163   I 52.793

Pass --nr to also run the c = 15 c0 leg. Geometry: r(HI) = 3.041 Bohr
(experimental r_e; the paper reports no geometry).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import basis_set_exchange as bse
from pyscf import gto
from pyscf.data.nist import LIGHT_SPEED

from paim4c import (
    basins,
    dhf,
    fields,
    grid,
    populations,
    provenance,
    raw_fields,
)

C0 = LIGHT_SPEED
HERE = Path(__file__).parent
PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def build_mol():
    s_h = gto.uncontract(
        gto.basis.parse(
            bse.get_basis("dyall-cv3z", elements="H", fmt="nwchem")
        )
    )
    s_i = gto.uncontract(
        gto.basis.parse(
            bse.get_basis("dyall-cv3z", elements="I", fmt="nwchem")
        )
    )
    return gto.M(
        atom="H 0 0 0; I 0 0 3.041",
        unit="Bohr",
        verbose=0,
        basis={"H": s_h, "I": s_i},
    )


def load_or_run(mol, chk: Path, light_speed=None):
    cval = C0 if light_speed is None else float(light_speed)
    if chk.exists():
        try:
            mf = dhf.load_dhf_checkpoint(mol, chk, expected_light_speed=cval)
            record = dhf.get_wavefunction_record(mf)
            print(
                f"loaded {chk.name}: E = {mf.e_tot:.8f}, "
                f"c = {record.light_speed:.12f}, run = {record.run_id}"
            )
            return mf
        except provenance.MissingProvenanceError as ex:
            print(
                f"legacy checkpoint rejected ({ex}); explicitly "
                "regenerating with typed provenance"
            )
    t0 = time.time()
    mf = dhf.run_dhf(
        mol,
        conv_tol=1e-8,
        max_cycle=80,
        light_speed=cval,
        checkpoint=chk,
    )
    record = dhf.get_wavefunction_record(mf)
    print(
        f"SCF E = {mf.e_tot:.8f} ({time.time() - t0:.0f}s), "
        f"saved {chk.name}, run = {record.run_id}"
    )
    return mf


def populations_for(mol, mf, cval, tag, spacing=0.12, margin=6.0):
    t0 = time.time()
    g = grid.CubeGrid.around(
        mol.atom_coords(),
        margin=margin,
        spacing=spacing,
        align=mol.atom_coords()[0],
    )
    cube_npz = HERE / f"hi_cv3z_{tag}_phi.npz"
    record = dhf.get_wavefunction_record(mf)
    phi = None
    if cube_npz.exists():
        try:
            artifact = provenance.load_field_npz(
                cube_npz, expected_record=record
            )
            phi = artifact.arrays["phi_md"]
            print(
                f"loaded {cube_npz.name}, source = "
                f"{artifact.record.source_checksum}"
            )
        except provenance.MissingProvenanceError as ex:
            print(
                f"legacy NPZ rejected ({ex}); explicitly regenerating "
                "from the verified wave function"
            )
    if phi is None:
        phi = fields.phi_md(mf, g.points())
        provenance.save_field_npz(
            cube_npz,
            record,
            phi_md=phi,
            origin=g.origin,
            step=g.step,
            shape=np.array(g.shape),
        )

    def rho_dirac(coords):
        return fields.rho_dirac(
            mf,
            coords,
            small_basis_convention=PHYSICAL,
            light_speed=cval,
        )

    res = basins.assign_basins(g, phi)
    rep_og = populations.quadrature_populations(
        mol, g, res, rho_dirac, mol.nelectron
    )
    res_ng = basins.assign_basins_neargrid(g, phi)
    rep_ng = populations.quadrature_populations(
        mol, g, res_ng, rho_dirac, mol.nelectron
    )
    rep = populations.ascent_populations(
        mol,
        lambda p: fields.phi_md_gradient(mf, p),
        rho_dirac,
        mol.atom_coords(),
        mol.nelectron,
    )
    print(f"grid {g.shape}, {len(res.maxima)} maxima, {time.time() - t0:.0f}s")
    print(f"  on-grid : {np.round(rep_og.populations, 4)}")
    print(f"  neargrid: {np.round(rep_ng.populations, 4)}")
    print(f"  ascent  : {np.round(rep.populations, 4)}  (primary)")
    return rep


def main():
    mol = build_mol()
    print("== HI dyall-cv3z(unc), c = c0 ==")
    mf = load_or_run(mol, HERE / "hi_cv3z_c0.chk")
    rep = populations_for(mol, mf, C0, "c0")
    print(
        f"populations: H {rep.populations[0]:.3f}  "
        f"I {rep.populations[1]:.3f}  "
        f"recovery {rep.recovery:.6f}"
    )
    print("paper       : H 1.121  I 52.816")

    if "--nr" in sys.argv:
        print("\n== HI dyall-cv3z(unc), c = 15 c0 ==")
        c15 = 15.0 * C0
        mf15 = load_or_run(mol, HERE / "hi_cv3z_15c0.chk", light_speed=c15)
        rep15 = populations_for(mol, mf15, c15, "15c0")
        print(
            f"populations: H {rep15.populations[0]:.3f}  "
            f"I {rep15.populations[1]:.3f}  "
            f"recovery {rep15.recovery:.6f}"
        )
        print("paper       : H 1.163  I 52.793")


if __name__ == "__main__":
    main()
