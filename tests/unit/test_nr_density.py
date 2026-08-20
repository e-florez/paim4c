"""TASK-01 contract tests for the nonrelativistic density."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from paim4c import fields


REALITY_TOL = 5e-13
UNITARY_TOL = 5e-12


def _mixed_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Maximum contract mixed error for two real-valued fields."""
    scale = np.maximum.reduce(
        (np.ones_like(actual), np.abs(actual), np.abs(expected))
    )
    return float(np.max(np.abs(actual - expected) / scale))


def _with_coefficients(mf, coefficients: np.ndarray):
    """Shallow-copy a mean-field object and replace only its orbitals."""
    changed = copy.copy(mf)
    changed.mo_coeff = coefficients
    return changed


def _contract_points(mf) -> tuple[np.ndarray, slice]:
    """Build 1000 seeded nuclear, nodal, tail, and generic probes."""
    nuclei = mf.mol.atom_coords()
    nodal = np.column_stack(
        (np.zeros(8), np.zeros(8), np.linspace(-2.0, 4.0, 8))
    )
    tail = np.array(
        [
            [-20.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [0.0, -20.0, 0.0],
            [0.0, 20.0, 0.0],
            [0.0, 0.0, -20.0],
            [0.0, 0.0, 20.0],
            [-12.0, 9.0, -15.0],
            [12.0, -9.0, 15.0],
        ]
    )
    n_fixed = len(nuclei) + len(nodal) + len(tail)
    rng = np.random.default_rng(20260817)
    generic = rng.uniform(-6.0, 6.0, size=(1000 - n_fixed, 3))
    points = np.vstack((nuclei, nodal, tail, generic))
    assert points.shape == (1000, 3)

    nodal_slice = slice(len(nuclei), len(nuclei) + len(nodal))
    occupied = mf.mo_occ > 0
    nodal_mos = (
        mf.mol.eval_gto("GTOval", points[nodal_slice])
        @ mf.mo_coeff[:, occupied]
    )
    assert np.all(np.min(np.abs(nodal_mos), axis=1) <= 1e-12)
    return points, nodal_slice


@pytest.mark.parametrize("phase", [1j, np.exp(0.3j)])
def test_rho_s_is_invariant_to_common_orbital_phase(hf_rhf, phase):
    """A physically irrelevant common phase cannot change rho^S."""
    points, _ = _contract_points(hf_rhf)
    reference = fields.rho_schrodinger(hf_rhf, points)
    coefficients = np.asarray(hf_rhf.mo_coeff, dtype=complex) * phase
    phased = _with_coefficients(hf_rhf, coefficients)

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        actual = fields.rho_schrodinger(phased, points)

    error = _mixed_error(actual, reference)
    assert error <= REALITY_TOL


def test_rho_s_is_invariant_to_complex_unitary_rotation(hf_rhf):
    """Equally occupied orbitals may be mixed by any unitary matrix."""
    points, _ = _contract_points(hf_rhf)
    reference = fields.rho_schrodinger(hf_rhf, points)
    occupied = np.flatnonzero(hf_rhf.mo_occ > 0)
    occupations = hf_rhf.mo_occ[occupied]
    assert np.all(occupations == occupations[0])

    rng = np.random.default_rng(8675309)
    trial = rng.normal(size=(len(occupied), len(occupied)))
    trial = trial + 1j * rng.normal(size=trial.shape)
    unitary, _ = np.linalg.qr(trial)
    coefficients = np.asarray(hf_rhf.mo_coeff, dtype=complex).copy()
    coefficients[:, occupied] = coefficients[:, occupied] @ unitary
    rotated = _with_coefficients(hf_rhf, coefficients)
    actual = fields.rho_schrodinger(rotated, points)

    error = _mixed_error(actual, reference)
    assert error <= UNITARY_TOL


def test_rho_s_is_positive_at_nuclear_nodal_and_tail_points(hf_rhf):
    """rho^S satisfies the pointwise positivity bound on 1000 probes."""
    points, _ = _contract_points(hf_rhf)
    coefficients = np.asarray(hf_rhf.mo_coeff, dtype=complex) * 1j
    phased = _with_coefficients(hf_rhf, coefficients)
    density = fields.rho_schrodinger(phased, points)
    local_scale = np.maximum(1.0, np.abs(density))

    assert np.all(np.isfinite(density))
    minimum_margin = float(np.min(density + REALITY_TOL * local_scale))
    assert minimum_margin >= 0.0


def test_rho_s_rejects_nonzero_imaginary_residual(hf_rhf, monkeypatch):
    """The complex contraction is checked before projection to real."""
    original_einsum = fields.np.einsum

    def contaminated_einsum(subscripts, *operands, **kwargs):
        result = original_einsum(subscripts, *operands, **kwargs)
        if subscripts == "gi,gi,i->g":
            result = result + 1e-3j
        return result

    monkeypatch.setattr(fields.np, "einsum", contaminated_einsum)
    with pytest.raises(ValueError, match="imaginary residual"):
        fields.rho_schrodinger(hf_rhf, np.zeros((3, 3)))
