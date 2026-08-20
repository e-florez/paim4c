"""TASK-06 packaged acceptance gates for contract rows A5, A6, and A8."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from paim4c import fields, provenance, raw_fields


ALGEBRA_TOL = 5e-13
ADAPTER_TOL = 1e-10
GRADIENT_TOL = 1e-6
COARSE_STEP = 2.0e-3
FINE_STEP = COARSE_STEP / 2.0
PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL
UNSCALED = raw_fields.SmallBasisConvention.UNSCALED_DERIVATIVE


@dataclass(frozen=True, slots=True)
class ClassifiedPoints:
    """Auditable nuclear, nodal, tail, and generic point partition."""

    coordinates: np.ndarray
    nuclear: slice
    nodal: slice
    tail: slice
    generic: slice


def _mixed_error(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = np.maximum.reduce(
        (np.ones_like(actual), np.abs(actual), np.abs(expected))
    )
    return float(np.max(np.abs(actual - expected) / scale))


def _classified_points(mf) -> ClassifiedPoints:
    """Return exactly 1000 seeded live-adapter points in four classes."""
    nuclei = mf.mol.atom_coords()
    nodal = np.column_stack(
        (np.zeros(12), np.zeros(12), np.linspace(-1.5, 3.2, 12))
    )
    tail = np.array(
        [
            [-12.0, 0.0, 0.0],
            [12.0, 0.0, 0.0],
            [0.0, -12.0, 0.0],
            [0.0, 12.0, 0.0],
            [0.0, 0.0, -12.0],
            [0.0, 0.0, 14.0],
            [-9.0, 7.0, -10.0],
            [9.0, -7.0, 12.0],
        ]
    )
    fixed_count = len(nuclei) + len(nodal) + len(tail)
    rng = np.random.default_rng(20260818)
    generic = rng.uniform(-6.0, 6.0, size=(1000 - fixed_count, 3))
    coordinates = np.vstack((nuclei, nodal, tail, generic))

    nuclear_slice = slice(0, len(nuclei))
    nodal_slice = slice(nuclear_slice.stop, nuclear_slice.stop + len(nodal))
    tail_slice = slice(nodal_slice.stop, nodal_slice.stop + len(tail))
    generic_slice = slice(tail_slice.stop, len(coordinates))
    return ClassifiedPoints(
        coordinates=coordinates,
        nuclear=nuclear_slice,
        nodal=nodal_slice,
        tail=tail_slice,
        generic=generic_slice,
    )


@pytest.fixture(scope="module")
def live_point_classes(hf_dhf) -> ClassifiedPoints:
    return _classified_points(hf_dhf)


def _selected_coefficients(mf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return explicit occupied large/pseudo-large coefficients and weights."""
    selected = np.flatnonzero(mf.mo_occ)
    n2c = mf.mol.nao_2c()
    return (
        mf.mo_coeff[:n2c, selected],
        mf.mo_coeff[n2c:, selected],
        np.asarray(mf.mo_occ[selected]),
    )


def _raw_phi_inputs(mf, coordinates: np.ndarray, *, gradient: bool):
    """Evaluate PySCF AOs, then expose only canonical raw-array inputs."""
    coefficients_large, coefficients_phi, occupations = _selected_coefficients(
        mf
    )
    ao = mf.mol.eval_gto("GTOval_spinor", coordinates)
    large = np.einsum("sgm,mi->gis", ao, coefficients_large, optimize=True)
    pseudo_large = np.einsum(
        "sgm,mi->gis", ao, coefficients_phi, optimize=True
    )
    result = {
        "large": large,
        "pseudo_large": pseudo_large,
        "occupations": occupations,
    }
    if gradient:
        ao_gradient = mf.mol.eval_gto("GTOval_ip_spinor", coordinates)
        result["gradient_large"] = np.einsum(
            "skgm,mi->gkis", ao_gradient, coefficients_large, optimize=True
        )
        result["gradient_pseudo_large"] = np.einsum(
            "skgm,mi->gkis", ao_gradient, coefficients_phi, optimize=True
        )
    return result


def _raw_phi(mf, coordinates: np.ndarray) -> np.ndarray:
    values, gradient = raw_fields.evaluate_phi_md(
        **_raw_phi_inputs(mf, coordinates, gradient=False)
    )
    assert gradient is None
    return values


def _central_gradient(
    evaluator, points: np.ndarray, step: float
) -> np.ndarray:
    """Second-order Cartesian central difference of a scalar evaluator."""
    result = np.empty_like(points)
    for axis in range(3):
        displacement = np.zeros(3)
        displacement[axis] = step
        result[:, axis] = (
            evaluator(points + displacement) - evaluator(points - displacement)
        ) / (2.0 * step)
    return result


def gradient_acceptance_metrics(
    analytic: np.ndarray,
    coarse: np.ndarray,
    fine: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Return the exact error model used by the packaged A8 assertion."""
    scale = np.maximum.reduce(
        (
            np.ones_like(analytic),
            np.abs(analytic),
            np.abs(coarse),
            np.abs(fine),
        )
    )
    coarse_error = np.max(np.abs(coarse - analytic) / scale, axis=1)
    fine_error = np.max(np.abs(fine - analytic) / scale, axis=1)
    ratio = coarse_error / fine_error
    richardson = fine + (fine - coarse) / 3.0
    richardson_scale = np.maximum.reduce(
        (np.ones_like(analytic), np.abs(analytic), np.abs(richardson))
    )
    richardson_error = np.abs(richardson - analytic) / richardson_scale
    return {
        "coarse_error": coarse_error,
        "fine_error": fine_error,
        "central_error_ratio": ratio,
        "richardson": richardson,
        "richardson_max_error": float(np.max(richardson_error)),
    }


def assert_gradient_acceptance(
    analytic: np.ndarray,
    coarse: np.ndarray,
    fine: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Apply the contract A8 model and mixed 1e-6 acceptance threshold."""
    metrics = gradient_acceptance_metrics(analytic, coarse, fine)
    ratio = np.asarray(metrics["central_error_ratio"])
    assert np.all((ratio >= 3.5) & (ratio <= 4.5)), (
        "central differences do not exhibit the required O(h^2) error model; "
        f"coarse/fine error ratios={ratio.tolist()}"
    )
    assert float(metrics["richardson_max_error"]) <= GRADIENT_TOL, (
        "step-size-extrapolated gradient exceeds the 1e-6 mixed tolerance; "
        f"error={metrics['richardson_max_error']:.12e}"
    )
    return metrics


def _gradient_points() -> tuple[np.ndarray, tuple[str, ...]]:
    """Three noncritical nuclear-adjacent, bonding, and tail probes."""
    return (
        np.array(
            [
                [0.09, -0.04, 0.03],
                [0.22, 0.11, 0.67],
                [3.25, 0.35, 0.25],
            ]
        ),
        ("nuclear-adjacent", "bonding", "tail"),
    )


def test_a8_raw_gradient_has_second_order_model_and_richardson_accuracy(
    h2_dhf,
):
    """Raw analytic gradient passes classed central/Richardson validation."""
    points, labels = _gradient_points()
    _, analytic = raw_fields.evaluate_phi_md(
        **_raw_phi_inputs(h2_dhf, points, gradient=True)
    )
    assert analytic is not None
    assert labels == ("nuclear-adjacent", "bonding", "tail")
    assert np.all(np.linalg.norm(analytic, axis=1) > 1e-5)
    coarse = _central_gradient(
        lambda displaced: _raw_phi(h2_dhf, displaced), points, COARSE_STEP
    )
    fine = _central_gradient(
        lambda displaced: _raw_phi(h2_dhf, displaced), points, FINE_STEP
    )
    assert_gradient_acceptance(analytic, coarse, fine)


def test_a8_adapter_gradient_has_second_order_model_and_richardson_accuracy(
    h2_dhf,
):
    """Adapter gradient passes against its independent scalar DM route."""
    points, labels = _gradient_points()
    _, analytic = fields.phi_md_gradient(h2_dhf, points)
    assert labels == ("nuclear-adjacent", "bonding", "tail")
    assert np.all(np.linalg.norm(analytic, axis=1) > 1e-5)

    def evaluator(displaced):
        return fields.phi_md_from_dm(h2_dhf, displaced)

    coarse = _central_gradient(evaluator, points, COARSE_STEP)
    fine = _central_gradient(evaluator, points, FINE_STEP)
    assert_gradient_acceptance(analytic, coarse, fine)


def test_a6_live_adapter_routes_agree_on_1000_audited_class_points(
    hf_dhf, live_point_classes
):
    """Direct, DM, and canonical rho adapters meet A6 on four classes."""
    classes = live_point_classes
    points = classes.coordinates
    assert points.shape == (1000, 3)
    assert classes.nuclear.stop - classes.nuclear.start == 2
    assert classes.nodal.stop - classes.nodal.start == 12
    assert classes.tail.stop - classes.tail.start == 8
    assert classes.generic.stop - classes.generic.start == 978
    np.testing.assert_array_equal(
        points[classes.nuclear], hf_dhf.mol.atom_coords()
    )

    nodal_ao = hf_dhf.mol.eval_gto("GTOval_spinor", points[classes.nodal])
    basis_function_is_nodal = np.all(nodal_ao == 0.0, axis=(0, 1))
    assert np.count_nonzero(basis_function_is_nodal) >= 2

    tail_ao = hf_dhf.mol.eval_gto("GTOval_spinor", points[classes.tail])
    tail_amplitudes = np.max(np.abs(tail_ao), axis=(0, 2))
    assert np.all(tail_amplitudes > 0.0)
    assert np.all(tail_amplitudes < 1e-10)

    direct = fields.dirac_fields(
        hf_dhf, points, small_basis_convention=UNSCALED
    )
    via_dm = fields.phi_md_from_dm(hf_dhf, points)
    canonical_density = fields.rho_dirac(
        hf_dhf, points, small_basis_convention=UNSCALED
    )
    assert _mixed_error(direct.phi_md, via_dm) <= ADAPTER_TOL
    assert _mixed_error(direct.rho_dirac, canonical_density) <= ADAPTER_TOL
    assert np.all(np.isfinite(direct.phi_md[classes.generic]))
    assert np.all(np.isfinite(direct.rho_dirac[classes.generic]))
    assert np.all(direct.rho_dirac[classes.tail] > 0.0)
    assert np.max(direct.rho_dirac[classes.tail]) < 1e-20


@pytest.mark.parametrize("mass", [1.0, 2.0, 0.5])
def test_a5_physical_s_equals_k_phi_identity_at_explicit_mass(
    hf_dhf, live_point_classes, mass
):
    """Direct |S|^2 equals |K Phi|^2/(4 m^2 c^2) at all classes."""
    points = live_point_classes.coordinates
    _, coefficients_phi, occupations = _selected_coefficients(hf_dhf)
    ao_sp = hf_dhf.mol.eval_gto("GTOval_sp_spinor", points)
    k_phi = np.einsum("sgm,mi->gis", ao_sp, coefficients_phi, optimize=True)
    record = provenance.get_wavefunction_record(hf_dhf)
    light_speed = record.light_speed
    physical_small = k_phi / (2.0 * mass * light_speed)
    direct_norm = np.einsum(
        "gis,gis,i->g",
        physical_small.conj(),
        physical_small,
        occupations,
        optimize=True,
    ).real
    formula_norm = np.einsum(
        "gis,gis,i->g",
        k_phi.conj(),
        k_phi,
        occupations,
        optimize=True,
    ).real / (4.0 * mass**2 * light_speed**2)
    assert _mixed_error(direct_norm, formula_norm) <= ALGEBRA_TOL

    zero_large = np.zeros_like(k_phi)
    physical = raw_fields.evaluate_rho_dirac(
        zero_large,
        occupations,
        small=physical_small,
        small_basis_convention=PHYSICAL,
        mass=mass,
        light_speed=light_speed,
    )
    unscaled = raw_fields.evaluate_rho_dirac(
        zero_large,
        occupations,
        k_phi=k_phi,
        small_basis_convention=UNSCALED,
        mass=mass,
        light_speed=light_speed,
    )
    assert _mixed_error(physical.rho_small, formula_norm) <= ALGEBRA_TOL
    assert _mixed_error(unscaled.rho_small, formula_norm) <= ALGEBRA_TOL
    assert physical.small_basis.convention is PHYSICAL
    assert physical.small_basis.mass == mass
    assert physical.small_basis.light_speed == light_speed
    assert physical.small_basis.external_density_scale is None
    assert unscaled.small_basis.convention is UNSCALED
    assert unscaled.small_basis.mass == mass
    assert unscaled.small_basis.light_speed == light_speed
    assert unscaled.small_basis.external_density_scale == (
        1.0 / (4.0 * mass**2 * light_speed**2)
    )
