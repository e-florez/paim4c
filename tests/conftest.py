"""Shared fixtures: small DHF/RHF wave functions and probe points."""

from __future__ import annotations

import numpy as np
import pytest

from pyscf import gto, scf

from paim4c import dhf, fields, populations, raw_fields


@pytest.fixture(scope="session")
def h2_mol():
    return gto.M(
        atom="H 0 0 0; H 0 0 1.4",
        basis="unc-sto-3g",
        unit="Bohr",
        verbose=0,
    )


@pytest.fixture(scope="session")
def hf_mol():
    return gto.M(
        atom="H 0 0 0; F 0 0 1.7325",
        basis="unc-sto-3g",
        unit="Bohr",
        verbose=0,
    )


@pytest.fixture(scope="session")
def hcl_mol():
    return gto.M(
        atom="H 0 0 0; Cl 0 0 2.4086",
        basis="unc-cc-pvdz",
        unit="Bohr",
        verbose=0,
    )


@pytest.fixture(scope="session")
def h2_dhf(h2_mol):
    return dhf.run_dhf(h2_mol, conv_tol=1e-11)


@pytest.fixture(scope="session")
def hf_dhf(hf_mol):
    return dhf.run_dhf(hf_mol, conv_tol=1e-11)


@pytest.fixture(scope="session")
def hcl_dhf(hcl_mol):
    return dhf.run_dhf(hcl_mol, conv_tol=1e-9)


@pytest.fixture(scope="session")
def hcl_ascent_report(hcl_mol, hcl_dhf):
    """Contract-strength ascent result reused by integration consumers."""
    return populations.ascent_populations(
        hcl_mol,
        lambda points: fields.phi_md_gradient(hcl_dhf, points),
        lambda points: fields.rho_dirac(
            hcl_dhf,
            points,
            small_basis_convention=raw_fields.SmallBasisConvention.PHYSICAL,
        ),
        hcl_mol.atom_coords(),
        hcl_mol.nelectron,
    )


@pytest.fixture(scope="session")
def hf_rhf(hf_mol):
    mf = scf.RHF(hf_mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mf


@pytest.fixture(scope="session")
def probe_points():
    rng = np.random.RandomState(7)
    pts = rng.uniform(-2.5, 4.0, size=(400, 3))
    pts[:, :2] *= 0.6
    return pts
