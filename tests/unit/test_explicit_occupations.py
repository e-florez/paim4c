"""TASK-02 PySCF-adapter tests for explicit occupation weights."""

from __future__ import annotations

import copy
import numpy as np

from paim4c import fields, raw_fields


TOL = 5e-13
PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def _mixed_error(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = np.maximum.reduce(
        (np.ones_like(actual), np.abs(actual), np.abs(expected))
    )
    return float(np.max(np.abs(actual - expected) / scale))


def _half_occupied(mf):
    changed = copy.copy(mf)
    changed.mo_occ = np.asarray(mf.mo_occ, dtype=float).copy()
    changed.mo_occ *= 0.5
    return changed


def test_all_pyscf_4c_adapters_honor_half_occupations(h2_dhf, probe_points):
    """Halving every explicit f_i halves all adapter output fields."""
    half = _half_occupied(h2_dhf)
    full_fields = fields.dirac_fields(
        h2_dhf, probe_points, small_basis_convention=PHYSICAL
    )
    half_fields = fields.dirac_fields(
        half, probe_points, small_basis_convention=PHYSICAL
    )
    for name in ("phi_md", "rho_dirac", "rho_large", "rho_small"):
        full_value = getattr(full_fields, name)
        half_value = getattr(half_fields, name)
        error = _mixed_error(half_value, 0.5 * full_value)
        assert error <= TOL, name
    assert half_fields.small_basis == full_fields.small_basis

    full_dm = fields.phi_md_from_dm(h2_dhf, probe_points)
    half_dm = fields.phi_md_from_dm(half, probe_points)
    assert _mixed_error(half_dm, 0.5 * full_dm) <= TOL

    full_phi, full_gradient = fields.phi_md_gradient(h2_dhf, probe_points)
    half_phi, half_gradient = fields.phi_md_gradient(half, probe_points)
    assert _mixed_error(half_phi, 0.5 * full_phi) <= TOL
    assert _mixed_error(half_gradient, 0.5 * full_gradient) <= TOL


def test_selected_coefficients_retain_explicit_weights(h2_dhf):
    """The adapter may select columns but must return their f_i values."""
    coefficients_large, coefficients_phi, occupations = (
        fields._occupied_coefficients(h2_dhf)
    )
    selected = np.flatnonzero(h2_dhf.mo_occ)
    np.testing.assert_array_equal(occupations, h2_dhf.mo_occ[selected])
    assert coefficients_large.shape[1] == len(occupations)
    assert coefficients_phi.shape[1] == len(occupations)


def test_rho_schrodinger_adapter_honors_mo_occ(hf_rhf, probe_points):
    """The canonical NR adapter retains explicit occupation weights."""
    half = _half_occupied(hf_rhf)
    full = fields.rho_schrodinger(hf_rhf, probe_points)
    scaled = fields.rho_schrodinger(half, probe_points)
    assert _mixed_error(scaled, 0.5 * full) <= TOL
    assert not hasattr(fields, "rhf_density")


def test_restricted_adapter_delegates_every_chunk(hf_rhf, monkeypatch):
    """A >CHUNK call exercises the raw validator in both adapter chunks."""
    calls = []
    original = raw_fields.evaluate_schrodinger_density

    def tracking_evaluator(orbitals, occupations):
        calls.append(len(orbitals))
        return original(orbitals, occupations)

    monkeypatch.setattr(
        raw_fields, "evaluate_schrodinger_density", tracking_evaluator
    )
    coords = np.zeros((fields.CHUNK + 1, 3))
    density = fields.rho_schrodinger(hf_rhf, coords)
    assert calls == [fields.CHUNK, 1]
    assert np.all(density >= 0.0)
