"""TASK-03 canonical naming and small-basis convention gates."""

from __future__ import annotations

from dataclasses import fields as dataclass_fields

import numpy as np
import pytest

import paim4c
from paim4c import audit_fields, fields, raw_fields


TOL = 5e-13
PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL
UNSCALED = raw_fields.SmallBasisConvention.UNSCALED_DERIVATIVE


def _mixed_error(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = np.maximum.reduce(
        (np.ones_like(actual), np.abs(actual), np.abs(expected))
    )
    return float(np.max(np.abs(actual - expected) / scale))


def _random_spinors(seed: int = 3103):
    rng = np.random.default_rng(seed)
    shape = (41, 3, 2)
    arrays = [
        rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(3)
    ]
    return (*arrays, np.array([0.25, 1.0, 0.6]))


def test_contract_names_are_importable_and_old_names_removed():
    """The package surface uses only the three canonical field names."""
    assert paim4c.phi_md is fields.phi_md
    assert paim4c.rho_dirac is fields.rho_dirac
    assert paim4c.rho_schrodinger is fields.rho_schrodinger
    assert not hasattr(fields, "rhf_density")
    assert not hasattr(fields, "rho_md")
    assert "rho_md" not in raw_fields.__all__

    primary_names = {
        item.name for item in dataclass_fields(fields.DiracFields)
    }
    assert primary_names == {
        "phi_md",
        "rho_dirac",
        "rho_large",
        "rho_small",
        "small_basis",
        "provenance",
    }
    assert "phi_paim4" not in primary_names
    assert "rho_ss_nospin" not in primary_names
    assert paim4c.audit_fields is audit_fields


def test_direct_physical_and_unscaled_conventions_agree():
    """Physical S and unscaled K-Phi give identical direct fields."""
    large, pseudo_large, k_phi, occupations = _random_spinors()
    mass = 2.3
    light_speed = 17.0
    physical_small = k_phi / (2.0 * mass * light_speed)
    physical = raw_fields.evaluate_spinor_fields(
        large,
        pseudo_large,
        occupations,
        small=physical_small,
        small_basis_convention=PHYSICAL,
        mass=mass,
        light_speed=light_speed,
    )
    unscaled = raw_fields.evaluate_spinor_fields(
        large,
        pseudo_large,
        occupations,
        k_phi=k_phi,
        small_basis_convention=UNSCALED,
        mass=mass,
        light_speed=light_speed,
    )
    for name in ("phi_md", "rho_dirac", "rho_large", "rho_small"):
        assert (
            _mixed_error(getattr(physical, name), getattr(unscaled, name))
            <= TOL
        )
    assert physical.small_basis.convention is PHYSICAL
    assert physical.small_basis.external_density_scale is None
    assert unscaled.small_basis.convention is UNSCALED
    expected = 1.0 / (4.0 * mass**2 * light_speed**2)
    assert unscaled.small_basis.external_density_scale == expected


def test_basis_dm_physical_and_unscaled_conventions_agree():
    """The two basis conventions agree through the independent DM route."""
    rng = np.random.default_rng(481)
    npoint, nspin, nbasis, nstate = 73, 2, 5, 4
    common_basis = rng.normal(size=(npoint, nspin, nbasis))
    common_basis = common_basis + 1j * rng.normal(size=common_basis.shape)
    k_basis = rng.normal(size=common_basis.shape)
    k_basis = k_basis + 1j * rng.normal(size=k_basis.shape)
    coefficients = [
        rng.normal(size=(nbasis, nstate))
        + 1j * rng.normal(size=(nbasis, nstate))
        for _ in range(3)
    ]
    occupations = np.array([0.8, 0.0, 1.2, 0.35])
    mass = 1.9
    light_speed = 29.0
    physical_basis = k_basis / (2.0 * mass * light_speed)

    physical, _ = raw_fields.evaluate_spinor_fields_from_basis(
        common_basis,
        physical_basis,
        *coefficients,
        occupations,
        small_basis_convention=PHYSICAL,
        mass=mass,
        light_speed=light_speed,
    )
    unscaled, _ = raw_fields.evaluate_spinor_fields_from_basis(
        common_basis,
        k_basis,
        *coefficients,
        occupations,
        small_basis_convention=UNSCALED,
        mass=mass,
        light_speed=light_speed,
    )
    for name in ("phi_md", "rho_dirac", "rho_large", "rho_small"):
        assert (
            _mixed_error(getattr(physical, name), getattr(unscaled, name))
            <= TOL
        )


def test_forbidden_convention_factor_combinations_raise():
    """Double scaling and the P2 linear-mass factor are rejected."""
    large, pseudo_large, k_phi, occupations = _random_spinors(720)
    mass = 2.0
    light_speed = 11.0
    correct = raw_fields.small_component_density_scale(mass, light_speed)
    wrong = 1.0 / (4.0 * mass * light_speed**2)
    physical_small = k_phi / (2.0 * mass * light_speed)

    with pytest.raises(
        ValueError, match="external density scale is forbidden"
    ):
        raw_fields.evaluate_spinor_fields(
            large,
            pseudo_large,
            occupations,
            small=physical_small,
            small_basis_convention=PHYSICAL,
            mass=mass,
            light_speed=light_speed,
            external_small_scale=correct,
        )
    with pytest.raises(ValueError, match=r"1/\(4\*m\*c\*\*2\)"):
        raw_fields.evaluate_spinor_fields(
            large,
            pseudo_large,
            occupations,
            k_phi=k_phi,
            small_basis_convention=UNSCALED,
            mass=mass,
            light_speed=light_speed,
            external_small_scale=wrong,
        )
    with pytest.raises(ValueError, match="requires small"):
        raw_fields.evaluate_spinor_fields(
            large,
            pseudo_large,
            occupations,
            k_phi=k_phi,
            small_basis_convention=PHYSICAL,
            mass=mass,
            light_speed=light_speed,
        )


def test_symbolic_mass_hbar_scaling_discriminates_p2_factor():
    """A numerical symbolic scan resolves m^-2 and hbar^2 independently."""
    rng = np.random.default_rng(9901)
    derivative_phi = 10.0 * (
        rng.normal(size=(19, 2, 2)) + 1j * rng.normal(size=(19, 2, 2))
    )
    large = np.zeros_like(derivative_phi)
    occupations = np.array([0.75, 1.25])
    light_speed = 3.0
    unscaled_norm = np.einsum(
        "gis,gis,i->g",
        derivative_phi.conj(),
        derivative_phi,
        occupations,
        optimize=True,
    ).real

    observed = {}
    for mass in (2.0, 3.0):
        for hbar in (0.7, 1.4):
            result = raw_fields.evaluate_rho_dirac(
                large,
                occupations,
                k_phi=hbar * derivative_phi,
                small_basis_convention=UNSCALED,
                mass=mass,
                light_speed=light_speed,
            )
            expected = (
                hbar**2 * unscaled_norm / (4.0 * mass**2 * light_speed**2)
            )
            assert _mixed_error(result.rho_small, expected) <= TOL
            observed[mass, hbar] = result.rho_small

    assert (
        _mixed_error(observed[3.0, 0.7], (4.0 / 9.0) * observed[2.0, 0.7])
        <= TOL
    )
    assert _mixed_error(observed[2.0, 1.4], 4.0 * observed[2.0, 0.7]) <= TOL
    wrong_linear_mass = 0.7**2 * unscaled_norm / (4.0 * 2.0 * light_speed**2)
    assert _mixed_error(observed[2.0, 0.7], wrong_linear_mass) > 1e-2


def test_pyscf_adapter_conventions_agree_and_are_recorded(
    h2_dhf, probe_points
):
    """The live adapter selects either convention without changing fields."""
    physical = fields.dirac_fields(
        h2_dhf, probe_points, small_basis_convention=PHYSICAL
    )
    unscaled = fields.dirac_fields(
        h2_dhf, probe_points, small_basis_convention=UNSCALED
    )
    for name in ("phi_md", "rho_dirac", "rho_large", "rho_small"):
        assert (
            _mixed_error(getattr(physical, name), getattr(unscaled, name))
            <= TOL
        )
    assert physical.small_basis.convention is PHYSICAL
    assert unscaled.small_basis.convention is UNSCALED

    audit = audit_fields.evaluate_paim4_audit_fields(
        h2_dhf, probe_points, small_basis_convention=PHYSICAL
    )
    assert isinstance(audit, audit_fields.AuditFields)
    assert not hasattr(physical, "phi_paim4")
    assert not hasattr(physical, "rho_ss_nospin")


def test_dirac_adapter_validates_every_chunk(h2_dhf, monkeypatch):
    """A multi-chunk adapter call cannot bypass the raw convention gate."""
    calls = []
    original = raw_fields.evaluate_spinor_fields

    def tracking_evaluator(*args, **kwargs):
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        raw_fields, "evaluate_spinor_fields", tracking_evaluator
    )
    coords = np.zeros((fields.CHUNK + 1, 3))
    result = fields.dirac_fields(
        h2_dhf, coords, small_basis_convention=PHYSICAL
    )
    assert calls == [fields.CHUNK, 1]
    assert result.small_basis.convention is PHYSICAL
