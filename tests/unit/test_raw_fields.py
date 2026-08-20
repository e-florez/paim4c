"""TASK-02 pure-NumPy tests for the weighted raw-spinor API."""

from __future__ import annotations

import numpy as np
import pytest

from paim4c import raw_fields


ALGEBRA_TOL = 5e-13
DM_TOL = 1e-10
MATRIX_TOL = 1e-13
PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL
UNSCALED = raw_fields.SmallBasisConvention.UNSCALED_DERIVATIVE
MASS = 1.7
LIGHT_SPEED = 23.0
RESULT_ARRAYS = (
    "phi_md",
    "rho_dirac",
    "rho_large",
    "rho_small",
    "grad_phi_md",
)


def _mixed_error(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = np.maximum.reduce(
        (np.ones_like(actual), np.abs(actual), np.abs(expected))
    )
    return float(np.max(np.abs(actual - expected) / scale))


@pytest.fixture(scope="module")
def manufactured_basis():
    """Pure-NumPy 1000-point nuclear/nodal/tail/generic fixture."""
    nuclei = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
    nodal = np.column_stack(
        (np.zeros(8), np.linspace(-1.5, 1.5, 8), np.linspace(-2.0, 3.0, 8))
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
    fixed = np.vstack((nuclei, nodal, tail))
    rng = np.random.default_rng(20260817)
    generic = rng.uniform(-6.0, 6.0, size=(1000 - len(fixed), 3))
    points = np.vstack((fixed, generic))

    x, y, z = points.T
    radius2 = np.einsum("ga,ga->g", points, points)
    envelope = np.exp(-0.24 * radius2)
    scalar_ao = np.column_stack(
        (
            np.exp(-0.45 * radius2),
            x * envelope,
            y * envelope,
            (z - 1.4) * envelope,
            (radius2 - 1.0) * np.exp(-0.18 * radius2),
        )
    )
    assert np.all(scalar_ao[len(nuclei) : len(nuclei) + 8, 1] == 0.0)

    spin_factors = np.array(
        [0.4 + 0.1j, -0.2 + 0.3j, 0.5 - 0.2j, 0.1 + 0.6j, -0.3j]
    )
    ao = np.empty((len(points), 2, scalar_ao.shape[1]), dtype=complex)
    ao[:, 0, :] = scalar_ao
    ao[:, 1, :] = scalar_ao * spin_factors
    small_ao = ao * np.array([0.13 - 0.04j, -0.07 + 0.09j])[None, :, None]

    gradient_envelope = np.exp(-0.12 * radius2)[:, None, None, None]
    gradient_ao = gradient_envelope * (
        rng.normal(size=(len(points), 3, 2, scalar_ao.shape[1]))
        + 1j * rng.normal(size=(len(points), 3, 2, scalar_ao.shape[1]))
    )

    n_basis = scalar_ao.shape[1]
    n_state = 5
    coefficients_large = rng.normal(size=(n_basis, n_state))
    coefficients_large = coefficients_large + 1j * rng.normal(
        size=(n_basis, n_state)
    )
    coefficients_phi = rng.normal(size=(n_basis, n_state))
    coefficients_phi = coefficients_phi + 1j * rng.normal(
        size=(n_basis, n_state)
    )
    coefficients_small = rng.normal(size=(n_basis, n_state))
    coefficients_small = coefficients_small + 1j * rng.normal(
        size=(n_basis, n_state)
    )
    occupations = np.array([0.75, 0.0, 1.25, 0.0, 0.4])

    return {
        "points": points,
        "ao": ao,
        "small_ao": small_ao,
        "gradient_ao": gradient_ao,
        "cl": coefficients_large,
        "cp": coefficients_phi,
        "cs": coefficients_small,
        "occupations": occupations,
    }


def _direct_values(fixture):
    ao = fixture["ao"]
    gradient_ao = fixture["gradient_ao"]
    return {
        "large": np.einsum("gsm,mi->gis", ao, fixture["cl"]),
        "pseudo_large": np.einsum("gsm,mi->gis", ao, fixture["cp"]),
        "small": np.einsum("gsm,mi->gis", fixture["small_ao"], fixture["cs"]),
        "gradient_large": np.einsum(
            "gasm,mi->gais", gradient_ao, fixture["cl"]
        ),
        "gradient_pseudo_large": np.einsum(
            "gasm,mi->gais", gradient_ao, fixture["cp"]
        ),
    }


def test_half_occupations_scale_every_raw_field(manufactured_basis):
    """Scaling all explicit f_i by one half scales every field."""
    values = _direct_values(manufactured_basis)
    occupations = manufactured_basis["occupations"]
    full = raw_fields.evaluate_spinor_fields(
        **values,
        occupations=occupations,
        small_basis_convention=PHYSICAL,
        mass=MASS,
        light_speed=LIGHT_SPEED,
    )
    half = raw_fields.evaluate_spinor_fields(
        **values,
        occupations=0.5 * occupations,
        small_basis_convention=PHYSICAL,
        mass=MASS,
        light_speed=LIGHT_SPEED,
    )
    for name in RESULT_ARRAYS:
        full_value = getattr(full, name)
        half_value = getattr(half, name)
        assert full_value is not None
        assert half_value is not None
        error = _mixed_error(half_value, 0.5 * full_value)
        assert error <= ALGEBRA_TOL, name
    assert half.small_basis == full.small_basis

    full_nr = raw_fields.evaluate_schrodinger_density(
        values["large"], occupations
    )
    half_nr = raw_fields.evaluate_schrodinger_density(
        values["large"], 0.5 * occupations
    )
    assert _mixed_error(half_nr, 0.5 * full_nr) <= ALGEBRA_TOL

    dm_arguments = (
        manufactured_basis["ao"],
        manufactured_basis["small_ao"],
        manufactured_basis["cl"],
        manufactured_basis["cp"],
        manufactured_basis["cs"],
    )
    full_dm, _ = raw_fields.evaluate_spinor_fields_from_basis(
        *dm_arguments,
        occupations,
        small_basis_convention=PHYSICAL,
        mass=MASS,
        light_speed=LIGHT_SPEED,
        gradient_common_ao=manufactured_basis["gradient_ao"],
    )
    half_dm, _ = raw_fields.evaluate_spinor_fields_from_basis(
        *dm_arguments,
        0.5 * occupations,
        small_basis_convention=PHYSICAL,
        mass=MASS,
        light_speed=LIGHT_SPEED,
        gradient_common_ao=manufactured_basis["gradient_ao"],
    )
    for name in RESULT_ARRAYS:
        full_value = getattr(full_dm, name)
        half_value = getattr(half_dm, name)
        assert full_value is not None
        assert half_value is not None
        error = _mixed_error(half_value, 0.5 * full_value)
        assert error <= ALGEBRA_TOL, f"DM {name}"
    assert half_dm.small_basis == full_dm.small_basis

    scalar_basis = manufactured_basis["ao"][:, 0, :]
    full_nr_dm, _ = raw_fields.evaluate_schrodinger_density_from_basis(
        scalar_basis, manufactured_basis["cl"], occupations
    )
    half_nr_dm, _ = raw_fields.evaluate_schrodinger_density_from_basis(
        scalar_basis, manufactured_basis["cl"], 0.5 * occupations
    )
    assert _mixed_error(half_nr_dm, 0.5 * full_nr_dm) <= ALGEBRA_TOL


def test_noncontiguous_occupations_build_weighted_density_matrices(
    manufactured_basis,
):
    """Zero-weight columns inside the state list are not sliced away."""
    fixture = manufactured_basis
    occupations = fixture["occupations"]
    matrices = raw_fields.build_spinor_density_matrices(
        fixture["cl"], fixture["cp"], fixture["cs"], occupations
    )

    expected_large = sum(
        occupations[index]
        * np.outer(fixture["cl"][:, index], fixture["cl"][:, index].conj())
        for index in range(len(occupations))
    )
    np.testing.assert_allclose(
        matrices.large_large, expected_large, rtol=0.0, atol=1e-14
    )

    for matrix in (
        matrices.large_large,
        matrices.pseudo_pseudo,
        matrices.small_small,
    ):
        relative = np.linalg.norm(matrix - matrix.conj().T) / max(
            1.0, np.linalg.norm(matrix)
        )
        assert relative <= MATRIX_TOL

    cross_relative = np.linalg.norm(
        matrices.pseudo_large - matrices.large_pseudo.conj().T
    ) / max(1.0, np.linalg.norm(matrices.pseudo_large))
    assert cross_relative <= MATRIX_TOL


def test_negative_phi_indefiniteness_fixture_is_exact():
    """L=0 and nonzero Phi returns the required negative scalar."""
    rng = np.random.default_rng(404)
    large = np.zeros((37, 4, 2), dtype=complex)
    pseudo_large = rng.normal(size=large.shape) + 1j * rng.normal(
        size=large.shape
    )
    occupations = np.array([1.0, 0.25, 0.0, 0.7])
    actual, gradient = raw_fields.evaluate_phi_md(
        large, pseudo_large, occupations
    )
    expected = -np.einsum(
        "gis,gis,i->g",
        pseudo_large.conj(),
        pseudo_large,
        occupations,
        optimize=True,
    ).real
    np.testing.assert_array_equal(actual, expected)
    assert gradient is None
    assert np.all(actual < 0.0)


def test_direct_and_dm_routes_agree_on_1000_classified_points(
    manufactured_basis,
):
    """Weighted direct and density-matrix contractions are independent."""
    fixture = manufactured_basis
    values = _direct_values(fixture)
    direct = raw_fields.evaluate_spinor_fields(
        **values,
        occupations=fixture["occupations"],
        small_basis_convention=PHYSICAL,
        mass=MASS,
        light_speed=LIGHT_SPEED,
    )
    via_dm, matrices = raw_fields.evaluate_spinor_fields_from_basis(
        fixture["ao"],
        fixture["small_ao"],
        fixture["cl"],
        fixture["cp"],
        fixture["cs"],
        fixture["occupations"],
        small_basis_convention=PHYSICAL,
        mass=MASS,
        light_speed=LIGHT_SPEED,
        gradient_common_ao=fixture["gradient_ao"],
    )
    assert len(fixture["points"]) == 1000
    for name in RESULT_ARRAYS:
        direct_value = getattr(direct, name)
        dm_value = getattr(via_dm, name)
        assert direct_value is not None
        assert dm_value is not None
        assert _mixed_error(dm_value, direct_value) <= DM_TOL, name
    assert via_dm.small_basis == direct.small_basis

    scalar_basis = fixture["ao"][:, 0, :]
    nr_orbitals = scalar_basis @ fixture["cl"]
    direct_nr = raw_fields.evaluate_schrodinger_density(
        nr_orbitals, fixture["occupations"]
    )
    dm_nr, nr_matrix = raw_fields.evaluate_schrodinger_density_from_basis(
        scalar_basis, fixture["cl"], fixture["occupations"]
    )
    assert _mixed_error(dm_nr, direct_nr) <= DM_TOL
    nr_relative = np.linalg.norm(nr_matrix - nr_matrix.conj().T) / max(
        1.0, np.linalg.norm(nr_matrix)
    )
    assert nr_relative <= MATRIX_TOL

    cross_relative = np.linalg.norm(
        matrices.pseudo_large - matrices.large_pseudo.conj().T
    ) / max(1.0, np.linalg.norm(matrices.pseudo_large))
    assert cross_relative <= MATRIX_TOL


def test_matrix_and_expanded_phi_agree_for_1000_complex_samples():
    """The raw expansion reproduces U-dagger Lambda U."""
    rng = np.random.default_rng(911)
    large = rng.normal(size=(1000, 3, 2))
    large = large + 1j * rng.normal(size=large.shape)
    pseudo_large = rng.normal(size=large.shape)
    pseudo_large = pseudo_large + 1j * rng.normal(size=large.shape)
    occupations = np.array([0.25, 1.0, 0.6])
    actual, _ = raw_fields.evaluate_phi_md(large, pseudo_large, occupations)
    combined = np.concatenate((large, pseudo_large), axis=2)
    identity = np.eye(2)
    zero = np.zeros((2, 2))
    lambda_matrix = np.block([[zero, identity], [identity, -identity]])
    expected = np.einsum(
        "gia,ab,gib,i->g",
        combined.conj(),
        lambda_matrix,
        combined,
        occupations,
        optimize=True,
    )
    assert np.max(np.abs(expected.imag)) <= ALGEBRA_TOL
    assert _mixed_error(actual, expected.real) <= ALGEBRA_TOL


def test_k_phi_mass_scaling_is_explicit(manufactured_basis):
    """The unscaled K-Phi route retains the required 1/(4 m^2 c^2)."""
    values = _direct_values(manufactured_basis)
    common = {
        "large": values["large"],
        "pseudo_large": values["pseudo_large"],
        "occupations": manufactured_basis["occupations"],
        "k_phi": values["small"],
    }
    mass_one = raw_fields.evaluate_spinor_fields(
        **common,
        small_basis_convention=UNSCALED,
        mass=1.0,
        light_speed=20.0,
    )
    mass_two = raw_fields.evaluate_spinor_fields(
        **common,
        small_basis_convention=UNSCALED,
        mass=2.0,
        light_speed=20.0,
    )
    assert (
        _mixed_error(mass_two.rho_small, 0.25 * mass_one.rho_small)
        <= ALGEBRA_TOL
    )
