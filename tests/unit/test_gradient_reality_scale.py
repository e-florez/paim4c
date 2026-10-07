"""Reality gate scaled by the summand magnitude of a contraction."""

from __future__ import annotations

import numpy as np
import pytest

from paim4c import raw_fields


def _random_spinors(
    rng: np.random.Generator, npoint: int, nstate: int
) -> tuple[np.ndarray, np.ndarray]:
    shape = (npoint, nstate, 2)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    gradient_shape = (npoint, 3, nstate, 2)
    gradients = rng.normal(size=gradient_shape) + 1j * rng.normal(
        size=gradient_shape
    )
    return values, gradients


def _reference_checked_real(
    values: np.ndarray, *, field_name: str, positive: bool
) -> np.ndarray:
    """The value-scaled gate exactly as it stood before the magnitude."""
    values = np.asarray(values)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{field_name} contains a non-finite value")
    scale = np.maximum(1.0, np.abs(values))
    residual = np.abs(values.imag)
    if np.any(residual > raw_fields.REALITY_TOL * scale):
        normalized = residual / scale
        raise ValueError(
            f"{field_name} imaginary residual exceeds the 5e-13 mixed "
            f"tolerance (maximum {np.max(normalized):.6e})"
        )
    real_values = values.real
    if positive:
        local_scale = np.maximum(1.0, np.abs(real_values))
        limit = -raw_fields.REALITY_TOL * local_scale
        if np.any(real_values < limit):
            margin = np.min(real_values - limit)
            raise ValueError(
                f"{field_name} violates the positivity tolerance "
                f"(minimum margin {margin:.6e})"
            )
    return real_values


def test_summand_scale_accepts_cancelled_roundoff_rejected_by_value_scale():
    values = np.array([[1e-12j, 1.5 + 0.0j, -2.0 + 0.0j]])
    magnitude = np.array([[1e4, 2.0, 3.0]])

    with pytest.raises(ValueError, match="mixed tolerance"):
        raw_fields._checked_real(values, field_name="grad", positive=False)

    accepted = raw_fields._checked_real(
        values, field_name="grad", positive=False, magnitude=magnitude
    )
    assert accepted.tobytes() == values.real.tobytes()

    # The scale is max(1, magnitude). Below 1 the absolute floor applies in
    # both directions, and a residual above 5e-13 of the magnitude fails.
    floored = raw_fields._checked_real(
        np.array([[4e-13j, 1.5, -2.0]]),
        field_name="grad",
        positive=False,
        magnitude=np.array([[1e-3, 2.0, 3.0]]),
    )
    assert floored.tobytes() == np.array([[0.0, 1.5, -2.0]]).tobytes()
    with pytest.raises(ValueError, match="summand magnitude"):
        raw_fields._checked_real(
            values,
            field_name="grad",
            positive=False,
            magnitude=np.array([[0.5, 2.0, 3.0]]),
        )
    with pytest.raises(ValueError, match="summand magnitude"):
        raw_fields._checked_real(
            np.array([[1e-8j, 1.5, -2.0]]),
            field_name="grad",
            positive=False,
            magnitude=magnitude,
        )


def test_missing_conjugate_is_rejected_under_the_summand_scale():
    rng = np.random.default_rng(20261008)
    values, gradients = _random_spinors(rng, npoint=40, nstate=7)
    weights = rng.uniform(0.1, 1.0, size=7)
    magnitude = 2.0 * np.einsum(
        "gais,gis,i->ga", np.abs(gradients), np.abs(values), weights
    )

    correct = np.einsum(
        "gais,gis,i->ga", gradients.conj(), values, weights
    ) + np.einsum("gis,gais,i->ga", values.conj(), gradients, weights)
    accepted = raw_fields._checked_real(
        correct, field_name="grad", positive=False, magnitude=magnitude
    )
    assert accepted.tobytes() == correct.real.tobytes()

    wrong = np.einsum("gais,gis,i->ga", gradients, values, weights) + (
        np.einsum("gis,gais,i->ga", values.conj(), gradients, weights)
    )
    # The error is of the order of the magnitude, not of roundoff.
    assert np.max(np.abs(wrong.imag) / magnitude) > 1e-2
    with pytest.raises(ValueError, match="summand magnitude"):
        raw_fields._checked_real(
            wrong, field_name="grad", positive=False, magnitude=magnitude
        )


@pytest.mark.parametrize("positive", [True, False])
def test_gate_without_magnitude_is_unchanged(positive):
    rng = np.random.default_rng(7)
    real = np.abs(rng.normal(size=200)) * rng.lognormal(sigma=4.0, size=200)
    limit = raw_fields.REALITY_TOL * np.maximum(1.0, real)
    passing = real + 1j * 0.9 * limit
    failing = passing.copy()
    failing[17] = real[17] + 1j * 1.2 * limit[17]
    negative = passing.copy()
    negative[3] = -1.5 * raw_fields.REALITY_TOL + 0.0j

    cases = (
        (passing, False),
        (failing, True),
        (negative, positive),
    )
    for values, rejected in cases:
        if rejected:
            with pytest.raises(ValueError) as reference:
                _reference_checked_real(
                    values, field_name="rho", positive=positive
                )
            for keywords in ({}, {"magnitude": None}):
                with pytest.raises(ValueError) as raised:
                    raw_fields._checked_real(
                        values, field_name="rho", positive=positive, **keywords
                    )
                assert str(raised.value) == str(reference.value)
            continue
        expected = _reference_checked_real(
            values, field_name="rho", positive=positive
        )
        for keywords in ({}, {"magnitude": None}):
            actual = raw_fields._checked_real(
                values, field_name="rho", positive=positive, **keywords
            )
            assert actual.tobytes() == expected.tobytes()


def test_malformed_magnitude_is_rejected():
    values = np.array([[0.5 + 0.0j, 1.0 + 0.0j, 2.0 + 0.0j]])
    for magnitude in (
        np.ones((3,)),
        np.array([[1.0, np.nan, 1.0]]),
        np.array([[1.0, -1.0, 1.0]]),
        np.array([[1.0 + 1.0j, 1.0, 1.0]]),
    ):
        with pytest.raises(ValueError, match="magnitude"):
            raw_fields._checked_real(
                values, field_name="grad", positive=False, magnitude=magnitude
            )


@pytest.fixture
def recorded_gate(monkeypatch):
    """Record the magnitude every reality check receives, then apply it."""
    calls: dict[str, list[np.ndarray | None]] = {}
    original = raw_fields._checked_real

    def recording(values, *, field_name, positive, magnitude=None):
        calls.setdefault(field_name, []).append(magnitude)
        return original(
            values,
            field_name=field_name,
            positive=positive,
            magnitude=magnitude,
        )

    monkeypatch.setattr(raw_fields, "_checked_real", recording)
    return calls


def _expected_pair(gradient, values, weights):
    products = np.abs(gradient) * np.abs(values)[:, None, :, :]
    return np.sum(products.sum(axis=3) * weights[None, None, :], axis=2)


def test_spinor_and_density_matrix_gradients_pass_summand_magnitude(
    recorded_gate,
):
    rng = np.random.default_rng(11)
    large, gradient_large = _random_spinors(rng, npoint=25, nstate=5)
    pseudo, gradient_pseudo = _random_spinors(rng, npoint=25, nstate=5)
    weights = rng.uniform(0.2, 1.0, size=5)

    raw_fields.evaluate_phi_md(
        large,
        pseudo,
        weights,
        gradient_large=gradient_large,
        gradient_pseudo_large=gradient_pseudo,
    )
    expected = 2.0 * (
        _expected_pair(gradient_large, pseudo, weights)
        + _expected_pair(gradient_pseudo, large, weights)
        + _expected_pair(gradient_pseudo, pseudo, weights)
    )
    (magnitude,) = recorded_gate["grad_phi_md"]
    assert magnitude is not None
    np.testing.assert_allclose(magnitude, expected, rtol=1e-12)
    assert recorded_gate["phi_md"] == [None]

    nbasis, nocc = 6, 3
    shape = (25, 2, nbasis)
    basis = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    gradient_shape = (25, 3, 2, nbasis)
    gradient_basis = rng.normal(size=gradient_shape) + 1j * rng.normal(
        size=gradient_shape
    )
    coefficients = rng.normal(size=(2, nbasis, nocc)) + 1j * rng.normal(
        size=(2, nbasis, nocc)
    )
    occupations = rng.uniform(0.2, 1.0, size=nocc)
    raw_fields.evaluate_phi_md_from_basis(
        basis,
        coefficients[0],
        coefficients[1],
        occupations,
        gradient_common_basis=gradient_basis,
    )
    left = coefficients[0] * occupations
    right = coefficients[1] * occupations
    matrix = (
        left @ coefficients[1].conj().T
        + right @ coefficients[0].conj().T
        - right @ coefficients[1].conj().T
    )
    weight = np.abs(matrix)
    expected_dm = np.zeros((25, 3))
    for a in range(3):
        for s in range(2):
            left_abs = np.abs(gradient_basis[:, a, s, :])
            right_abs = np.abs(basis[:, s, :])
            expected_dm[:, a] += np.einsum(
                "gm,mn,gn->g", left_abs, weight, right_abs
            ) + np.einsum("gm,mn,gn->g", right_abs, weight, left_abs)
    (magnitude_dm,) = recorded_gate["grad_phi_md_dm"]
    assert magnitude_dm is not None
    np.testing.assert_allclose(magnitude_dm, expected_dm, rtol=1e-12)
    assert recorded_gate["phi_md_dm"] == [None]


def test_rho_dirac_gradient_passes_summand_magnitude(hf_dhf, recorded_gate):
    from paim4c import fields, provenance

    mol = hf_dhf.mol
    points = np.array([[0.1, -0.2, 0.3], [0.0, 0.0, 1.7325], [0.4, 0.1, 2.5]])
    fields.rho_dirac_gradient(
        hf_dhf, points, small_basis_convention="physical"
    )

    light_speed, mass, _ = provenance.resolve_evaluation_constants(
        hf_dhf, light_speed=None, mass=None
    )
    n2c = mol.nao_2c()
    occupied = np.nonzero(hf_dhf.mo_occ)[0]
    weights = np.asarray(hf_dhf.mo_occ[occupied], dtype=float)
    large_c = hf_dhf.mo_coeff[:n2c, occupied]
    small_c = hf_dhf.mo_coeff[n2c:, occupied] / (2.0 * mass * light_speed)
    large = (mol.eval_gto("GTOval_spinor", points) @ large_c).transpose(
        1, 2, 0
    )
    small = (mol.eval_gto("GTOval_sp_spinor", points) @ small_c).transpose(
        1, 2, 0
    )
    gradient_large = (
        mol.eval_gto("GTOval_ip_spinor", points) @ large_c
    ).transpose(2, 1, 3, 0)
    gradient_small = (
        mol.eval_gto("GTOval_ipsp_spinor", points) @ small_c
    ).transpose(2, 1, 3, 0)
    expected = 2.0 * (
        _expected_pair(gradient_large, large, weights)
        + _expected_pair(gradient_small, small, weights)
    )
    (magnitude,) = recorded_gate["grad_rho_dirac"]
    assert magnitude is not None
    np.testing.assert_allclose(magnitude, expected, rtol=1e-10)
    for name in ("rho_dirac", "rho_large", "rho_small"):
        assert all(item is None for item in recorded_gate[name])


def test_audit_phi_paim4_gradient_passes_summand_magnitude(
    hf_dhf, recorded_gate
):
    from paim4c import audit_fields

    mol = hf_dhf.mol
    points = np.array([[0.1, -0.2, 0.3], [0.0, 0.0, 1.7325], [0.4, 0.1, 2.5]])
    audit_fields.phi_paim4_gradient(hf_dhf, points)

    n2c = mol.nao_2c()
    occupied = np.nonzero(hf_dhf.mo_occ)[0]
    weights = np.asarray(hf_dhf.mo_occ[occupied], dtype=float)
    large_c = hf_dhf.mo_coeff[:n2c, occupied]
    pseudo_c = hf_dhf.mo_coeff[n2c:, occupied]
    ao = mol.eval_gto("GTOval_spinor", points)
    ao_gradient = mol.eval_gto("GTOval_ip_spinor", points)
    large = (ao @ large_c).transpose(1, 2, 0)
    pseudo = (ao @ pseudo_c).transpose(1, 2, 0)
    gradient_large = (ao_gradient @ large_c).transpose(2, 1, 3, 0)
    gradient_pseudo = (ao_gradient @ pseudo_c).transpose(2, 1, 3, 0)
    # Pairs inside the 1/2-weighted cross term count once, the others twice.
    expected = (
        2.0 * _expected_pair(gradient_large, large, weights)
        + _expected_pair(gradient_large, pseudo, weights)
        + _expected_pair(gradient_pseudo, large, weights)
        + 2.0 * _expected_pair(gradient_pseudo, pseudo, weights)
    )
    (magnitude,) = recorded_gate["grad_phi_paim4"]
    assert magnitude is not None
    np.testing.assert_allclose(magnitude, expected, rtol=1e-12)
    for name in ("phi_paim4_cross", "rho_schrodinger"):
        assert all(item is None for item in recorded_gate[name])
