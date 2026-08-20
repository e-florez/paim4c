"""Contract tests T1/T3: field identities, reality, normalization."""

from __future__ import annotations

import numpy as np

from pyscf import dft
from pyscf.dft import r_numint

from paim4c import audit_fields, fields, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def _spinors(mf, coords):
    cl, cs, _ = fields._occupied_coefficients(mf)
    ao_l = mf.mol.eval_gto("GTOval_spinor", coords)
    psi_l = np.einsum("sgm,mi->sgi", ao_l, cl)
    phi = np.einsum("sgm,mi->sgi", ao_l, cs)
    return psi_l, phi


def test_t1a_phi_md_dual_assembly_agrees(hf_dhf, probe_points):
    f = fields.dirac_fields(
        hf_dhf, probe_points, small_basis_convention=PHYSICAL
    )
    via_dm = fields.phi_md_from_dm(hf_dhf, probe_points)
    scale = np.abs(f.phi_md).max()
    assert np.abs(f.phi_md - via_dm).max() <= 1e-10 * scale


def test_t1b_phi_md_structural_identity(hf_dhf, probe_points):
    f = fields.dirac_fields(
        hf_dhf, probe_points, small_basis_convention=PHYSICAL
    )
    psi_l, phi = _spinors(hf_dhf, probe_points)
    dev = phi - psi_l
    rho_dev = np.einsum("sgi,sgi->g", dev.conj(), dev).real
    expected = f.rho_large - rho_dev
    scale = np.abs(f.phi_md).max()
    assert np.abs(f.phi_md - expected).max() <= 1e-10 * scale


def test_t1c_phi_md_bounded_by_large_density(hf_dhf, probe_points):
    f = fields.dirac_fields(
        hf_dhf, probe_points, small_basis_convention=PHYSICAL
    )
    assert np.all(f.phi_md <= f.rho_large + 1e-12)


def test_t3_rho_d_normalization_and_oracle(hf_mol, hf_dhf):
    grids = dft.gen_grid.Grids(hf_mol)
    grids.level = 2
    grids.build()
    f = fields.dirac_fields(
        hf_dhf, grids.coords, small_basis_convention=PHYSICAL
    )
    n = float(np.dot(grids.weights, f.rho_dirac))
    assert abs(n - hf_mol.nelectron) <= 1e-3 * hf_mol.nelectron

    ni = r_numint.RNumInt()
    ao = ni.eval_ao(hf_mol, grids.coords, deriv=0, with_s=True)
    oracle = ni.eval_rho(hf_mol, ao, hf_dhf.make_rdm1(), xctype="LDA")
    oracle = oracle[0].real if oracle.ndim == 2 else oracle.real
    assert np.abs(f.rho_dirac - oracle).max() <= 1e-10 * oracle.max()


def test_t3_rho_s_normalization(hf_mol, hf_rhf):
    grids = dft.gen_grid.Grids(hf_mol)
    grids.level = 2
    grids.build()
    rho = fields.rho_schrodinger(hf_rhf, grids.coords)
    n = float(np.dot(grids.weights, rho))
    assert abs(n - hf_mol.nelectron) <= 1e-3 * hf_mol.nelectron


def test_ss_spin_term_is_globally_neutral(hf_mol, hf_dhf):
    grids = dft.gen_grid.Grids(hf_mol)
    grids.level = 2
    grids.build()
    f = fields.dirac_fields(
        hf_dhf, grids.coords, small_basis_convention=PHYSICAL
    )
    audit = audit_fields.evaluate_paim4_audit_fields(
        hf_dhf, grids.coords, small_basis_convention=PHYSICAL
    )
    diff = f.rho_small - audit.rho_ss_nospin
    integral = float(np.dot(grids.weights, diff))
    assert abs(integral) <= 1e-6
