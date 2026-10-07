"""PySCF-independent weighted contractions for QTAIM scalar fields.

Array conventions
-----------------
Spinor values have shape ``(npoint, nstate, nspin)``.  Their Cartesian
gradients have shape ``(npoint, 3, nstate, nspin)``.  Basis values have
shape ``(npoint, nspin, nbasis)`` and basis gradients have shape
``(npoint, 3, nspin, nbasis)``.  Every entry point requires the explicit
one-dimensional occupation array ``f_i``; no occupation is inferred here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


REALITY_TOL = 5e-13


class SmallBasisConvention(str, Enum):
    """Supported representations of the physical small component."""

    PHYSICAL = "physical"
    UNSCALED_DERIVATIVE = "unscaled_derivative"


@dataclass(slots=True, frozen=True)
class SmallBasisMetadata:
    """Recorded convention and scale for one field evaluation."""

    convention: SmallBasisConvention
    mass: float
    light_speed: float
    external_density_scale: float | None
    k_operator: str = "K=-i*hbar*sigma.grad"

    @property
    def density_scale(self) -> float:
        """Factor applied to the supplied small-component norm."""
        if self.external_density_scale is None:
            return 1.0
        return self.external_density_scale


@dataclass(slots=True, frozen=True)
class RawDiracDensity:
    """Physical Dirac density and its convention metadata."""

    rho_dirac: np.ndarray
    rho_large: np.ndarray
    rho_small: np.ndarray
    small_basis: SmallBasisMetadata


@dataclass(slots=True, frozen=True)
class RawSpinorFields:
    """Weighted pointwise fields evaluated from raw spinor arrays."""

    phi_md: np.ndarray
    rho_dirac: np.ndarray
    rho_large: np.ndarray
    rho_small: np.ndarray
    small_basis: SmallBasisMetadata
    grad_phi_md: np.ndarray | None = None


@dataclass(slots=True, frozen=True)
class SpinorDensityMatrices:
    """Explicitly occupied density-matrix blocks, ``C_A f C_B^dagger``."""

    large_large: np.ndarray
    large_pseudo: np.ndarray
    pseudo_large: np.ndarray
    pseudo_pseudo: np.ndarray
    small_small: np.ndarray

    @property
    def phi_md(self) -> np.ndarray:
        """Common-basis matrix ``P_LPhi + P_PhiL - P_PhiPhi``."""
        if not (
            self.large_pseudo.shape
            == self.pseudo_large.shape
            == self.pseudo_pseudo.shape
        ):
            raise ValueError(
                "phi_md density-matrix blocks require a common basis"
            )
        return self.large_pseudo + self.pseudo_large - self.pseudo_pseudo


def _occupations(values: np.ndarray, nstate: int) -> np.ndarray:
    """Return validated, real, nonnegative explicit occupations."""
    occupations = np.asarray(values)
    if occupations.ndim != 1 or len(occupations) != nstate:
        raise ValueError(
            f"occupations must have shape ({nstate},), got {occupations.shape}"
        )
    if not np.all(np.isfinite(occupations)):
        raise ValueError("occupations contain a non-finite value")
    if np.iscomplexobj(occupations):
        if np.any(np.abs(occupations.imag) > REALITY_TOL):
            raise ValueError("occupations must be real")
        occupations = occupations.real
    occupations = np.asarray(occupations, dtype=float)
    if np.any(occupations < 0.0):
        raise ValueError("occupations must be nonnegative")
    return occupations


def _spinors(name: str, values: np.ndarray) -> np.ndarray:
    """Validate the canonical ``(point, state, spin)`` layout."""
    spinors = np.asarray(values)
    if spinors.ndim != 3 or spinors.shape[2] != 2:
        raise ValueError(
            f"{name} must have shape (npoint, nstate, 2), got {spinors.shape}"
        )
    if not np.all(np.isfinite(spinors)):
        raise ValueError(f"{name} contains a non-finite value")
    return spinors


def _matching_spinors(
    large: np.ndarray, other: np.ndarray, other_name: str
) -> tuple[np.ndarray, np.ndarray]:
    large_values = _spinors("large", large)
    other_values = _spinors(other_name, other)
    if other_values.shape != large_values.shape:
        raise ValueError(
            f"{other_name} shape {other_values.shape} does not match "
            f"large shape {large_values.shape}"
        )
    return large_values, other_values


def _gradient(
    name: str, values: np.ndarray, spinor_shape: tuple[int, ...]
) -> np.ndarray:
    gradient = np.asarray(values)
    expected = (spinor_shape[0], 3, spinor_shape[1], spinor_shape[2])
    if gradient.shape != expected:
        raise ValueError(
            f"{name} must have shape {expected}, got {gradient.shape}"
        )
    if not np.all(np.isfinite(gradient)):
        raise ValueError(f"{name} contains a non-finite value")
    return gradient


def _checked_real(
    values: np.ndarray,
    *,
    field_name: str,
    positive: bool,
    magnitude: np.ndarray | None = None,
) -> np.ndarray:
    """Apply the contract's mixed reality and optional positivity checks.

    Parameters
    ----------
    values : np.ndarray
        Complex contraction whose exact value is real.
    field_name : str
        Name reported in errors.
    positive : bool
        Whether the real part must also be non-negative.
    magnitude : np.ndarray, optional
        Summand magnitude of ``values``, with the same shape: for every
        entry, the sum of ``|t_k|`` over the terms ``t_k`` of the
        contraction whose exact sum is real. When given, the imaginary
        residual is compared with ``REALITY_TOL * max(1, magnitude)``
        instead of ``REALITY_TOL * max(1, |values|)``.

    Returns
    -------
    np.ndarray
        The real part of ``values``.

    Raises
    ------
    ValueError
        If a value is not finite, the imaginary residual exceeds the
        tolerance, a positive field is negative beyond the tolerance, or
        ``magnitude`` is malformed.

    Notes
    -----
    A contraction such as ``sum_k conj(a_k) b_k + conj(b_k) a_k`` is real
    in exact arithmetic for any inputs, so its computed imaginary part is
    summation roundoff, bounded by about ``n u sum_k |t_k|`` for ``n``
    terms and unit roundoff ``u``. The bound scales with the summand
    magnitude, not with the result. A gradient component that cancels, by
    symmetry or at a critical point near a heavy nucleus, can be many
    orders of magnitude smaller than its terms, and the value scale then
    rejects pure roundoff. Comparing with the summand magnitude restores
    the scale of the bound without loosening the gate: a missing complex
    conjugate or a mispaired term leaves an imaginary part of the order of
    the magnitude itself, far above ``REALITY_TOL``. For a sum of
    non-negative terms, such as a density, the magnitude equals
    ``|values|`` and both scales coincide.
    """
    values = np.asarray(values)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{field_name} contains a non-finite value")
    if magnitude is None:
        scale = np.maximum(1.0, np.abs(values))
        residual = np.abs(values.imag)
        if np.any(residual > REALITY_TOL * scale):
            normalized = residual / scale
            raise ValueError(
                f"{field_name} imaginary residual exceeds the 5e-13 mixed "
                f"tolerance (maximum {np.max(normalized):.6e})"
            )
    else:
        summands = np.asarray(magnitude)
        if summands.shape != values.shape:
            raise ValueError(
                f"{field_name} magnitude shape {summands.shape} does not "
                f"match value shape {values.shape}"
            )
        if np.iscomplexobj(summands) or not np.all(np.isfinite(summands)):
            raise ValueError(f"{field_name} magnitude must be finite real")
        if np.any(summands < 0.0):
            raise ValueError(f"{field_name} magnitude must be non-negative")
        scale = np.maximum(1.0, summands)
        residual = np.abs(values.imag)
        if np.any(residual > REALITY_TOL * scale):
            normalized = residual / scale
            raise ValueError(
                f"{field_name} imaginary residual exceeds the 5e-13 "
                "tolerance relative to max(1, summand magnitude) "
                f"(maximum {np.max(normalized):.6e})"
            )
    real_values = values.real
    if positive:
        local_scale = np.maximum(1.0, np.abs(real_values))
        limit = -REALITY_TOL * local_scale
        if np.any(real_values < limit):
            margin = np.min(real_values - limit)
            raise ValueError(
                f"{field_name} violates the positivity tolerance "
                f"(minimum margin {margin:.6e})"
            )
    return real_values


def _pair_magnitude(
    gradient: np.ndarray, values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Return ``sum_i |w_i| sum_s |d_a x_is| |y_is|``, shape (npoint, 3).

    One conjugate pair ``conj(d_a x) y + conj(y) d_a x`` contributes twice
    this amount to the summand magnitude of a gradient contraction.
    """
    return np.einsum(
        "gais,gis,i->ga",
        np.abs(gradient),
        np.abs(values),
        np.abs(weights),
        optimize=True,
    )


def small_component_density_scale(mass: float, light_speed: float) -> float:
    """Return the only permitted external SS scale, ``1/(4 m^2 c^2)``."""
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("mass must be finite and positive")
    if not np.isfinite(light_speed) or light_speed <= 0.0:
        raise ValueError("light_speed must be finite and positive")
    return 1.0 / (4.0 * mass**2 * light_speed**2)


def small_basis_metadata(
    convention: SmallBasisConvention | str,
    *,
    mass: float,
    light_speed: float,
    external_small_scale: float | None = None,
) -> SmallBasisMetadata:
    """Validate, normalize, and record one small-basis convention.

    A physical basis already contains ``1/(2 m c)`` and therefore rejects
    every external factor.  An unscaled ``K chi`` basis uses exactly
    ``1/(4 m^2 c^2)`` at the density level.  If an explicit external scale
    is supplied, it must match that expression at the recorded ``m`` and
    ``c``.
    """
    try:
        selected = SmallBasisConvention(convention)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in SmallBasisConvention)
        raise ValueError(
            f"small_basis_convention must be one of {{{allowed}}}"
        ) from exc

    expected = small_component_density_scale(mass, light_speed)
    if selected is SmallBasisConvention.PHYSICAL:
        if external_small_scale is not None:
            raise ValueError(
                "physical small basis already contains 1/(2*m*c); "
                "an external density scale is forbidden"
            )
        scale = None
    else:
        scale = (
            expected
            if external_small_scale is None
            else float(external_small_scale)
        )
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                "external_small_scale must be finite and positive"
            )
        scale_tolerance = 32.0 * np.finfo(float).eps
        if not np.isclose(scale, expected, rtol=scale_tolerance, atol=0.0):
            raise ValueError(
                "unscaled derivative basis requires exactly "
                "1/(4*m**2*c**2); 1/(4*m*c**2) is forbidden"
            )

    return SmallBasisMetadata(
        convention=selected,
        mass=float(mass),
        light_speed=float(light_speed),
        external_density_scale=scale,
    )


def evaluate_phi_md(
    large: np.ndarray,
    pseudo_large: np.ndarray,
    occupations: np.ndarray,
    *,
    gradient_large: np.ndarray | None = None,
    gradient_pseudo_large: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate weighted ``phi_md`` and, when supplied, its gradient."""
    large, pseudo_large = _matching_spinors(
        large, pseudo_large, "pseudo_large"
    )
    weights = _occupations(occupations, large.shape[1])
    phi_complex = (
        np.einsum(
            "gis,gis,i->g",
            large.conj(),
            pseudo_large,
            weights,
            optimize=True,
        )
        + np.einsum(
            "gis,gis,i->g",
            pseudo_large.conj(),
            large,
            weights,
            optimize=True,
        )
        - np.einsum(
            "gis,gis,i->g",
            pseudo_large.conj(),
            pseudo_large,
            weights,
            optimize=True,
        )
    )
    phi_md = _checked_real(phi_complex, field_name="phi_md", positive=False)

    if gradient_large is None and gradient_pseudo_large is None:
        return phi_md, None
    if gradient_large is None or gradient_pseudo_large is None:
        raise ValueError(
            "gradient_large and gradient_pseudo_large must be supplied "
            "together"
        )
    gradient_large = _gradient("gradient_large", gradient_large, large.shape)
    gradient_pseudo_large = _gradient(
        "gradient_pseudo_large", gradient_pseudo_large, large.shape
    )
    gradient_complex = (
        np.einsum(
            "gais,gis,i->ga",
            gradient_large.conj(),
            pseudo_large,
            weights,
            optimize=True,
        )
        + np.einsum(
            "gis,gais,i->ga",
            pseudo_large.conj(),
            gradient_large,
            weights,
            optimize=True,
        )
        + np.einsum(
            "gis,gais,i->ga",
            large.conj(),
            gradient_pseudo_large,
            weights,
            optimize=True,
        )
        + np.einsum(
            "gais,gis,i->ga",
            gradient_pseudo_large.conj(),
            large,
            weights,
            optimize=True,
        )
        - np.einsum(
            "gais,gis,i->ga",
            gradient_pseudo_large.conj(),
            pseudo_large,
            weights,
            optimize=True,
        )
        - np.einsum(
            "gis,gais,i->ga",
            pseudo_large.conj(),
            gradient_pseudo_large,
            weights,
            optimize=True,
        )
    )
    magnitude = 2.0 * (
        _pair_magnitude(gradient_large, pseudo_large, weights)
        + _pair_magnitude(gradient_pseudo_large, large, weights)
        + _pair_magnitude(gradient_pseudo_large, pseudo_large, weights)
    )
    gradient_phi = _checked_real(
        gradient_complex,
        field_name="grad_phi_md",
        positive=False,
        magnitude=magnitude,
    )
    return phi_md, gradient_phi


def evaluate_rho_dirac(
    large: np.ndarray,
    occupations: np.ndarray,
    *,
    small_basis_convention: SmallBasisConvention | str,
    small: np.ndarray | None = None,
    k_phi: np.ndarray | None = None,
    mass: float = 1.0,
    light_speed: float,
    external_small_scale: float | None = None,
) -> RawDiracDensity:
    """Evaluate ``rho_dirac`` under one enforced small-basis convention."""
    large = _spinors("large", large)
    metadata = small_basis_metadata(
        small_basis_convention,
        mass=mass,
        light_speed=light_speed,
        external_small_scale=external_small_scale,
    )
    if metadata.convention is SmallBasisConvention.PHYSICAL:
        if small is None or k_phi is not None:
            raise ValueError(
                "physical convention requires small and forbids k_phi"
            )
        large, physical_small = _matching_spinors(large, small, "small")
        small_values = physical_small
    else:
        if k_phi is None or small is not None:
            raise ValueError(
                "unscaled_derivative convention requires k_phi and "
                "forbids small"
            )
        large, k_phi_values = _matching_spinors(large, k_phi, "k_phi")
        small_values = k_phi_values

    weights = _occupations(occupations, large.shape[1])
    rho_large_complex = np.einsum(
        "gis,gis,i->g", large.conj(), large, weights, optimize=True
    )
    rho_small_complex = (
        np.einsum(
            "gis,gis,i->g",
            small_values.conj(),
            small_values,
            weights,
            optimize=True,
        )
        * metadata.density_scale
    )
    rho_large = _checked_real(
        rho_large_complex, field_name="rho_large", positive=True
    )
    rho_small = _checked_real(
        rho_small_complex, field_name="rho_small", positive=True
    )
    rho_dirac = _checked_real(
        rho_large_complex + rho_small_complex,
        field_name="rho_dirac",
        positive=True,
    )
    return RawDiracDensity(
        rho_dirac=rho_dirac,
        rho_large=rho_large,
        rho_small=rho_small,
        small_basis=metadata,
    )


def evaluate_spinor_fields(
    large: np.ndarray,
    pseudo_large: np.ndarray,
    occupations: np.ndarray,
    *,
    small_basis_convention: SmallBasisConvention | str,
    small: np.ndarray | None = None,
    k_phi: np.ndarray | None = None,
    mass: float = 1.0,
    light_speed: float,
    external_small_scale: float | None = None,
    gradient_large: np.ndarray | None = None,
    gradient_pseudo_large: np.ndarray | None = None,
) -> RawSpinorFields:
    """Evaluate the canonical weighted fields from raw spinor arrays."""
    phi_md, gradient_phi = evaluate_phi_md(
        large,
        pseudo_large,
        occupations,
        gradient_large=gradient_large,
        gradient_pseudo_large=gradient_pseudo_large,
    )
    density = evaluate_rho_dirac(
        large,
        occupations,
        small_basis_convention=small_basis_convention,
        small=small,
        k_phi=k_phi,
        mass=mass,
        light_speed=light_speed,
        external_small_scale=external_small_scale,
    )
    return RawSpinorFields(
        phi_md=phi_md,
        rho_dirac=density.rho_dirac,
        rho_large=density.rho_large,
        rho_small=density.rho_small,
        small_basis=density.small_basis,
        grad_phi_md=gradient_phi,
    )


def evaluate_schrodinger_density(
    orbitals: np.ndarray, occupations: np.ndarray
) -> np.ndarray:
    """Evaluate weighted ``rho_schrodinger`` from scalar/spinor orbitals.

    The state axis is axis 1.  Any trailing component axes are summed.
    """
    orbitals = np.asarray(orbitals)
    if orbitals.ndim < 2:
        raise ValueError("orbitals must have shape (npoint, nstate, ...)")
    if not np.all(np.isfinite(orbitals)):
        raise ValueError("orbitals contain a non-finite value")
    weights = _occupations(occupations, orbitals.shape[1])
    if orbitals.ndim == 2:
        complex_density = np.einsum(
            "gi,gi,i->g",
            orbitals.conj(),
            orbitals,
            weights,
            optimize=True,
        )
    else:
        flattened = orbitals.reshape(orbitals.shape[0], orbitals.shape[1], -1)
        complex_density = np.einsum(
            "gic,gic,i->g",
            flattened.conj(),
            flattened,
            weights,
            optimize=True,
        )
    return _checked_real(
        complex_density, field_name="rho_schrodinger", positive=True
    )


def weighted_cross_density_matrix(
    left_coefficients: np.ndarray,
    right_coefficients: np.ndarray,
    occupations: np.ndarray,
) -> np.ndarray:
    """Build ``C_left diag(f) C_right^dagger`` without state slicing."""
    left = np.asarray(left_coefficients)
    right = np.asarray(right_coefficients)
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("coefficient arrays must be two-dimensional")
    if left.shape[1] != right.shape[1]:
        raise ValueError("coefficient arrays must have the same state count")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("coefficients contain a non-finite value")
    weights = _occupations(occupations, left.shape[1])
    return (left * weights[None, :]) @ right.conj().T


def weighted_density_matrix(
    coefficients: np.ndarray, occupations: np.ndarray
) -> np.ndarray:
    """Build the Hermitian weighted matrix ``C diag(f) C^dagger``."""
    return weighted_cross_density_matrix(
        coefficients, coefficients, occupations
    )


def build_spinor_density_matrices(
    coefficients_large: np.ndarray,
    coefficients_pseudo_large: np.ndarray,
    coefficients_small: np.ndarray,
    occupations: np.ndarray,
) -> SpinorDensityMatrices:
    """Build every explicitly occupied block needed by the DM route."""
    return SpinorDensityMatrices(
        large_large=weighted_density_matrix(coefficients_large, occupations),
        large_pseudo=weighted_cross_density_matrix(
            coefficients_large, coefficients_pseudo_large, occupations
        ),
        pseudo_large=weighted_cross_density_matrix(
            coefficients_pseudo_large, coefficients_large, occupations
        ),
        pseudo_pseudo=weighted_density_matrix(
            coefficients_pseudo_large, occupations
        ),
        small_small=weighted_density_matrix(coefficients_small, occupations),
    )


def _basis(name: str, values: np.ndarray) -> np.ndarray:
    basis = np.asarray(values)
    if basis.ndim == 2:
        basis = basis[:, None, :]
    if basis.ndim != 3:
        raise ValueError(
            f"{name} must have shape (npoint, nspin, nbasis), got "
            f"{basis.shape}"
        )
    if not np.all(np.isfinite(basis)):
        raise ValueError(f"{name} contains a non-finite value")
    return basis


def _contract_density_matrix(
    left_basis: np.ndarray,
    matrix: np.ndarray,
    right_basis: np.ndarray,
) -> np.ndarray:
    left_basis = _basis("left_basis", left_basis)
    right_basis = _basis("right_basis", right_basis)
    matrix = np.asarray(matrix)
    if left_basis.shape[:2] != right_basis.shape[:2]:
        raise ValueError("basis arrays must share point and spin dimensions")
    if matrix.shape != (left_basis.shape[2], right_basis.shape[2]):
        raise ValueError("density-matrix dimensions do not match the bases")
    return np.einsum(
        "gsm,mn,gsn->g",
        left_basis,
        matrix,
        right_basis.conj(),
        optimize=True,
    )


def _phi_from_common_basis(
    common_basis: np.ndarray,
    phi_matrix: np.ndarray,
    gradient_common_basis: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    basis = _basis("common_basis", common_basis)
    phi_complex = _contract_density_matrix(basis, phi_matrix, basis)
    phi_md = _checked_real(phi_complex, field_name="phi_md_dm", positive=False)
    if gradient_common_basis is None:
        return phi_md, None
    gradient = np.asarray(gradient_common_basis)
    expected = (basis.shape[0], 3, basis.shape[1], basis.shape[2])
    if gradient.shape != expected:
        raise ValueError(
            f"gradient_common_basis must have shape {expected}, got "
            f"{gradient.shape}"
        )
    gradient_complex = np.einsum(
        "gasm,mn,gsn->ga",
        gradient,
        phi_matrix,
        basis.conj(),
        optimize=True,
    ) + np.einsum(
        "gsm,mn,gasn->ga",
        basis,
        phi_matrix,
        gradient.conj(),
        optimize=True,
    )
    absolute_basis = np.abs(basis)
    absolute_gradient = np.abs(gradient)
    absolute_matrix = np.abs(phi_matrix)
    magnitude = np.einsum(
        "gasm,mn,gsn->ga",
        absolute_gradient,
        absolute_matrix,
        absolute_basis,
        optimize=True,
    ) + np.einsum(
        "gsm,mn,gasn->ga",
        absolute_basis,
        absolute_matrix,
        absolute_gradient,
        optimize=True,
    )
    gradient_phi = _checked_real(
        gradient_complex,
        field_name="grad_phi_md_dm",
        positive=False,
        magnitude=magnitude,
    )
    return phi_md, gradient_phi


def evaluate_phi_md_from_basis(
    common_basis: np.ndarray,
    coefficients_large: np.ndarray,
    coefficients_pseudo_large: np.ndarray,
    occupations: np.ndarray,
    *,
    gradient_common_basis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate weighted ``phi_md`` through its common-basis DM."""
    large_pseudo = weighted_cross_density_matrix(
        coefficients_large, coefficients_pseudo_large, occupations
    )
    pseudo_large = weighted_cross_density_matrix(
        coefficients_pseudo_large, coefficients_large, occupations
    )
    pseudo_pseudo = weighted_density_matrix(
        coefficients_pseudo_large, occupations
    )
    phi_matrix = large_pseudo + pseudo_large - pseudo_pseudo
    return _phi_from_common_basis(
        common_basis, phi_matrix, gradient_common_basis
    )


def evaluate_spinor_fields_from_basis(
    common_basis: np.ndarray,
    small_basis: np.ndarray,
    coefficients_large: np.ndarray,
    coefficients_pseudo_large: np.ndarray,
    coefficients_small: np.ndarray,
    occupations: np.ndarray,
    *,
    small_basis_convention: SmallBasisConvention | str,
    mass: float = 1.0,
    light_speed: float,
    external_small_scale: float | None = None,
    gradient_common_ao: np.ndarray | None = None,
) -> tuple[RawSpinorFields, SpinorDensityMatrices]:
    """Evaluate all fields through convention-aware weighted DMs."""
    metadata = small_basis_metadata(
        small_basis_convention,
        mass=mass,
        light_speed=light_speed,
        external_small_scale=external_small_scale,
    )
    matrices = build_spinor_density_matrices(
        coefficients_large,
        coefficients_pseudo_large,
        coefficients_small,
        occupations,
    )
    phi_md, gradient_phi = _phi_from_common_basis(
        common_basis, matrices.phi_md, gradient_common_ao
    )
    rho_large_complex = _contract_density_matrix(
        common_basis, matrices.large_large, common_basis
    )
    rho_small_complex = (
        _contract_density_matrix(
            small_basis,
            matrices.small_small,
            small_basis,
        )
        * metadata.density_scale
    )
    rho_large = _checked_real(
        rho_large_complex, field_name="rho_large_dm", positive=True
    )
    rho_small = _checked_real(
        rho_small_complex, field_name="rho_small_dm", positive=True
    )
    rho_dirac = _checked_real(
        rho_large_complex + rho_small_complex,
        field_name="rho_dirac_dm",
        positive=True,
    )
    result = RawSpinorFields(
        phi_md=phi_md,
        rho_dirac=rho_dirac,
        rho_large=rho_large,
        rho_small=rho_small,
        small_basis=metadata,
        grad_phi_md=gradient_phi,
    )
    return result, matrices


def evaluate_schrodinger_density_from_basis(
    basis: np.ndarray,
    coefficients: np.ndarray,
    occupations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``rho_schrodinger`` through ``C diag(f) C^dagger``."""
    matrix = weighted_density_matrix(coefficients, occupations)
    complex_density = _contract_density_matrix(basis, matrix, basis)
    density = _checked_real(
        complex_density,
        field_name="rho_schrodinger_dm",
        positive=True,
    )
    return density, matrix


__all__ = [
    "REALITY_TOL",
    "RawDiracDensity",
    "RawSpinorFields",
    "SmallBasisConvention",
    "SmallBasisMetadata",
    "SpinorDensityMatrices",
    "build_spinor_density_matrices",
    "evaluate_phi_md",
    "evaluate_phi_md_from_basis",
    "evaluate_rho_dirac",
    "evaluate_schrodinger_density",
    "evaluate_schrodinger_density_from_basis",
    "evaluate_spinor_fields",
    "evaluate_spinor_fields_from_basis",
    "small_basis_metadata",
    "small_component_density_scale",
    "weighted_cross_density_matrix",
    "weighted_density_matrix",
]
