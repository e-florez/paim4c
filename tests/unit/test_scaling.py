"""Contract test T4: c-scaling rates and the NR endpoint.

The exact identities (dossier F3) fix the decay rates:
  || phi^MD - rho^D ||          ~ c^-2  (dominated by rho_SS)
  || phi^MD - rho^D + rho_SS || ~ c^-4  (this is |Phi - Psi^L|^2)
A wrong pseudo-large construction breaks the -4 slope immediately.
"""

from __future__ import annotations

import numpy as np

from pyscf import scf

from paim4c import dhf, fields, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def _fields_at_c(mol, cval, coords):
    mf = dhf.run_dhf(mol, conv_tol=1e-12, light_speed=cval)
    return fields.dirac_fields(
        mf,
        coords,
        small_basis_convention=PHYSICAL,
        light_speed=cval,
    )


def _slope(cs, norms):
    x = np.log(np.asarray(cs, dtype=float))
    y = np.log(np.asarray(norms))
    return float(np.polyfit(x, y, 1)[0])


def test_t4_scaling_rates(h2_mol, probe_points):
    cs = [20.0, 40.0, 80.0]
    n2 = []
    n4 = []
    for cval in cs:
        f = _fields_at_c(h2_mol, cval, probe_points)
        n2.append(np.abs(f.phi_md - f.rho_dirac).max())
        n4.append(np.abs(f.phi_md - (f.rho_dirac - f.rho_small)).max())
    assert abs(_slope(cs, n2) + 2.0) <= 0.2
    assert abs(_slope(cs, n4) + 4.0) <= 0.2


def test_t4_nr_endpoint(h2_mol, probe_points):
    cval = 15.0 * 137.0359
    f = _fields_at_c(h2_mol, cval, probe_points)
    mf1c = scf.RHF(h2_mol)
    mf1c.conv_tol = 1e-12
    mf1c.kernel()
    assert mf1c.converged
    rho_s = fields.rho_schrodinger(mf1c, probe_points)
    scale = rho_s.max()
    assert np.abs(f.phi_md - rho_s).max() <= 1e-6 * scale
    assert np.abs(f.rho_dirac - rho_s).max() <= 1e-6 * scale
