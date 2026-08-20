"""Historical C11 fail-before study for basin populations (HCl).

Basins are rebuilt from phi^MD cubes at successively finer spacings;
populations integrate rho^D on a fixed Becke quadrature (level 3), so
the drift isolates the convergence of the basin *surfaces* with cube
spacing. These lattices are deliberately the recorded non-nested C11
sequence and cannot satisfy D4. TASK-08's strict nested/fixed-domain
validator rejects such input; recovery near one is normalization only.
"""

from __future__ import annotations

import time

import numpy as np

from pyscf import gto

from paim4c import basins, dhf, fields, grid, populations, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def main() -> None:
    mol = gto.M(
        atom="H 0 0 0; Cl 0 0 2.4086",
        basis="unc-cc-pvdz",
        unit="Bohr",
        verbose=0,
    )
    mf = dhf.run_dhf(mol, conv_tol=1e-9)
    print(f"DHF E = {mf.e_tot:.8f}")

    def rho_dirac(coords: np.ndarray) -> np.ndarray:
        return fields.rho_dirac(mf, coords, small_basis_convention=PHYSICAL)

    prev = None
    for spacing in (0.20, 0.14, 0.10, 0.07):
        t0 = time.time()
        g = grid.CubeGrid.around(
            mol.atom_coords(),
            margin=6.5,
            spacing=spacing,
            align=mol.atom_coords()[0],
        )
        f = fields.dirac_fields(
            mf, g.points(), small_basis_convention=PHYSICAL
        )
        res = basins.assign_basins(g, f.phi_md)
        rep = populations.quadrature_populations(
            mol, g, res, rho_dirac, mol.nelectron
        )
        drift = ""
        if prev is not None:
            d = np.abs(rep.populations - prev).max()
            drift = f"  max drift vs previous: {d:.5f} e"
        print(
            f"spacing {spacing:.2f}: shape {g.shape}, "
            f"pops {np.round(rep.populations, 5)}, "
            f"recovery {rep.recovery:.6f}, "
            f"{time.time() - t0:.0f}s{drift}"
        )
        prev = rep.populations


if __name__ == "__main__":
    main()
