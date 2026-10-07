"""Independent scalar-field critical-point refinement.

Directional roots are bracketed and bisected using analytic gradients. General
three-dimensional candidates use a trust-region Newton iteration whose
Hessian is a step-extrapolated derivative of the same analytic gradient.
``phi_md`` and ``rho_dirac`` are intentionally passed as separate callables;
this module has no coincidence path.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Callable, Literal, NamedTuple, get_args

import numpy as np
from pyscf.data import elements
from pyscf.data import radii as pyscf_radii

from paim4c.grid import CubeGrid


FieldGradient = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
SupportField = Callable[[np.ndarray], np.ndarray]

_EPS = float(np.finfo(float).eps)


FailureKind = Literal[
    "left_bounds",
    "below_support_floor",
    "stalled",
    "max_iterations",
    "singular_hessian",
    "invalid_input",
    "invalid_field",
]
FAILURE_KINDS: tuple[FailureKind, ...] = get_args(FailureKind)
BENIGN_FAILURE_KINDS: tuple[FailureKind, ...] = (
    "left_bounds",
    "below_support_floor",
)


class CriticalPointError(ValueError):
    """A critical point could not be bracketed or refined reliably.

    ``kind`` names the failure path, one of ``FAILURE_KINDS``, so callers
    need not parse the message. Input validation uses the default
    ``invalid_input``.
    """

    def __init__(
        self, message: str, kind: FailureKind = "invalid_input"
    ) -> None:
        if kind not in FAILURE_KINDS:
            raise ValueError(f"unknown critical-point failure kind {kind!r}")
        super().__init__(message)
        self.kind: FailureKind = kind

    def __reduce__(self) -> tuple[type[CriticalPointError], tuple[str, str]]:
        return type(self), (str(self), self.kind)


@dataclass(slots=True, frozen=True)
class HessianEstimate:
    """Richardson-extrapolated Hessian and discretization estimate."""

    matrix: np.ndarray
    eigenvalues: np.ndarray
    max_error: float
    step: float


@dataclass(slots=True, frozen=True)
class CriticalPoint:
    """A refined scalar-field stationary point with numerical uncertainty."""

    coordinates: np.ndarray
    value: float
    gradient_norm: float
    hessian: np.ndarray
    hessian_eigenvalues: np.ndarray
    uncertainty: float
    hessian_uncertainty: float
    rank: int
    signature: int
    classification: str
    method: str
    iterations: int


def _evaluate(
    field: FieldGradient, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=float)
    try:
        values, gradients = field(points)
    except CriticalPointError:
        raise
    except (ValueError, ArithmeticError) as exc:
        raise CriticalPointError(
            f"field raised {type(exc).__name__} for {points.shape[0]} "
            f"point(s) centred at {_location(points.mean(axis=0))}: {exc}",
            kind="invalid_field",
        ) from exc
    values = np.asarray(values, dtype=float)
    gradients = np.asarray(gradients, dtype=float)
    if values.shape != (points.shape[0],) or gradients.shape != points.shape:
        raise CriticalPointError(
            "field must return value shape (n,) and gradient shape (n, 3)",
            kind="invalid_field",
        )
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(gradients)):
        raise CriticalPointError(
            "field returned NaN or infinity", kind="invalid_field"
        )
    return values, gradients


def numerical_hessian(
    field: FieldGradient,
    point: np.ndarray,
    *,
    step: float = 2e-4,
) -> HessianEstimate:
    """Differentiate analytic gradients at ``h`` and ``h/2`` and extrapolate.

    ``max_error`` is the largest entry of ``|extrapolated - fine|``. It
    estimates the error of the fine-step Hessian; it is not a bound on the
    error of the extrapolated matrix, which exceeds it when gradient noise
    dominates the truncation error.
    """
    center = np.asarray(point, dtype=float)
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise CriticalPointError("point must be one finite Cartesian position")
    if not np.isfinite(step) or step <= 0.0:
        raise CriticalPointError("Hessian step must be finite and positive")

    def estimate(h: float) -> np.ndarray:
        displacements = np.vstack((np.eye(3) * h, -np.eye(3) * h))
        _, gradients = _evaluate(field, center[None, :] + displacements)
        result = ((gradients[:3] - gradients[3:]) / (2.0 * h)).T
        return 0.5 * (result + result.T)

    coarse = estimate(step)
    fine = estimate(0.5 * step)
    extrapolated = (4.0 * fine - coarse) / 3.0
    extrapolated = 0.5 * (extrapolated + extrapolated.T)
    error = float(np.max(np.abs(extrapolated - fine)))
    eigenvalues = np.linalg.eigvalsh(extrapolated)
    return HessianEstimate(
        matrix=extrapolated,
        eigenvalues=eigenvalues,
        max_error=error,
        step=float(0.5 * step),
    )


def _check_band(tolerance: float, error_factor: float) -> None:
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise CriticalPointError(
            "eigenvalue tolerance must be finite and non-negative"
        )
    if not np.isfinite(error_factor) or error_factor < 0.0:
        raise CriticalPointError(
            "Hessian error factor must be finite and non-negative"
        )


def _classification(
    eigenvalues: np.ndarray,
    tolerance: float,
    error: float,
    error_factor: float,
) -> tuple[int, int, str]:
    """Count Hessian signs that the numerical error cannot flip.

    See the Notes of ``refine_critical_point`` for the error band.
    """
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    threshold = max(tolerance * scale, error_factor * error)
    signs = np.sign(eigenvalues[np.abs(eigenvalues) > threshold]).astype(int)
    rank = int(signs.size)
    signature = int(signs.sum())
    names = {
        (3, -3): "attractor_(3,-3)",
        (3, -1): "bond_(3,-1)",
        (3, 1): "ring_(3,+1)",
        (3, 3): "cage_(3,+3)",
    }
    return (
        rank,
        signature,
        names.get((rank, signature), f"degenerate_({rank},{signature:+d})"),
    )


def _newton_step_norm(hessian: np.ndarray, gradient: np.ndarray) -> float:
    """Return ``|H^-1 g|``; infinite if ``H`` has an exact zero eigenvalue."""
    eigenvalues, vectors = np.linalg.eigh(hessian)
    if np.any(eigenvalues == 0.0):
        return float(np.inf)
    return float(np.linalg.norm((vectors.T @ gradient) / eigenvalues))


def _record(
    field: FieldGradient,
    coordinates: np.ndarray,
    *,
    position_uncertainty: float,
    hessian_step: float,
    eigenvalue_tolerance: float,
    hessian_error_factor: float,
    method: str,
    iterations: int,
    hessian: HessianEstimate | None = None,
) -> CriticalPoint:
    values, gradients = _evaluate(field, coordinates[None, :])
    if hessian is None:
        hessian = numerical_hessian(field, coordinates, step=hessian_step)
    rank, signature, classification = _classification(
        hessian.eigenvalues,
        eigenvalue_tolerance,
        hessian.max_error,
        hessian_error_factor,
    )
    gradient_norm = float(np.linalg.norm(gradients[0]))
    residual_position = _newton_step_norm(hessian.matrix, gradients[0])
    uncertainty = max(float(position_uncertainty), residual_position)
    return CriticalPoint(
        coordinates=coordinates.copy(),
        value=float(values[0]),
        gradient_norm=gradient_norm,
        hessian=hessian.matrix,
        hessian_eigenvalues=hessian.eigenvalues,
        uncertainty=uncertainty,
        hessian_uncertainty=hessian.max_error,
        rank=rank,
        signature=signature,
        classification=classification,
        method=method,
        iterations=int(iterations),
    )


def find_axis_brackets(
    field: FieldGradient,
    origin: np.ndarray,
    direction: np.ndarray,
    interval: tuple[float, float],
    *,
    samples: int = 257,
) -> list[tuple[float, float]]:
    """Find sign-changing analytic directional-derivative brackets."""
    start, stop = map(float, interval)
    axis = np.asarray(direction, dtype=float)
    base = np.asarray(origin, dtype=float)
    if base.shape != (3,) or axis.shape != (3,):
        raise CriticalPointError("origin and direction must have shape (3,)")
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm <= 0.0:
        raise CriticalPointError("direction must be finite and nonzero")
    if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
        raise CriticalPointError("axis interval must be finite and increasing")
    if (
        isinstance(samples, bool)
        or not isinstance(samples, int)
        or samples < 3
    ):
        raise CriticalPointError("samples must be an integer >= 3")
    axis = axis / norm
    parameters = np.linspace(start, stop, samples)
    _, gradients = _evaluate(field, base + parameters[:, None] * axis)
    derivatives = gradients @ axis
    brackets: list[tuple[float, float]] = []
    for index in range(samples - 1):
        left = derivatives[index]
        right = derivatives[index + 1]
        if left == 0.0:
            half = 0.5 * (parameters[1] - parameters[0])
            brackets.append(
                (parameters[index] - half, parameters[index] + half)
            )
        elif left * right < 0.0:
            brackets.append((parameters[index], parameters[index + 1]))
    return brackets


def refine_axis_root(
    field: FieldGradient,
    origin: np.ndarray,
    direction: np.ndarray,
    bracket: tuple[float, float],
    *,
    coordinate_tolerance: float = 1e-10,
    gradient_tolerance: float = 1e-8,
    max_iterations: int = 100,
    hessian_step: float = 2e-4,
    eigenvalue_tolerance: float = 1e-10,
    hessian_error_factor: float = 10.0,
) -> CriticalPoint:
    """Bisect a bracketed analytic directional derivative and report a CP.

    Hessian signs are counted only outside the error band described for
    ``refine_critical_point``.
    """
    base = np.asarray(origin, dtype=float)
    axis = np.asarray(direction, dtype=float)
    if base.shape != (3,) or axis.shape != (3,):
        raise CriticalPointError("origin and direction must have shape (3,)")
    axis_norm = float(np.linalg.norm(axis))
    if not np.isfinite(axis_norm) or axis_norm <= 0.0:
        raise CriticalPointError("direction must be finite and nonzero")
    axis = axis / axis_norm
    left, right = map(float, bracket)
    if not np.isfinite(left) or not np.isfinite(right) or right <= left:
        raise CriticalPointError("root bracket must be finite and increasing")
    if coordinate_tolerance <= 0.0 or gradient_tolerance <= 0.0:
        raise CriticalPointError("root tolerances must be positive")
    _check_band(eigenvalue_tolerance, hessian_error_factor)

    def derivative(parameter: float) -> float:
        _, gradients = _evaluate(field, (base + parameter * axis)[None, :])
        return float(gradients[0] @ axis)

    f_left = derivative(left)
    f_right = derivative(right)
    if f_left * f_right > 0.0:
        raise CriticalPointError(
            "directional derivative does not change sign across bracket"
        )
    iterations = 0
    while iterations < max_iterations:
        middle = 0.5 * (left + right)
        f_middle = derivative(middle)
        iterations += 1
        if right - left <= 2.0 * coordinate_tolerance:
            break
        if f_middle == 0.0:
            left = middle - coordinate_tolerance
            right = middle + coordinate_tolerance
            break
        if f_left * f_middle <= 0.0:
            right = middle
            f_right = f_middle
        else:
            left = middle
            f_left = f_middle
    else:
        raise CriticalPointError(
            "axis root did not converge within max_iterations"
        )
    parameter = 0.5 * (left + right)
    coordinates = base + parameter * axis
    record = _record(
        field,
        coordinates,
        position_uncertainty=0.5 * (right - left),
        hessian_step=hessian_step,
        eigenvalue_tolerance=eigenvalue_tolerance,
        hessian_error_factor=hessian_error_factor,
        method="bracketed_axis_bisection",
        iterations=iterations,
    )
    if record.gradient_norm > gradient_tolerance:
        raise CriticalPointError(
            f"refined axis root has |gradient|={record.gradient_norm:.6e}; "
            "the supplied axis is not a full symmetry constraint"
        )
    return record


def grid_candidate_seeds(
    grid: CubeGrid,
    gradients: np.ndarray,
    *,
    merge_radius: float | None = None,
) -> np.ndarray:
    """Seed cells in which every Cartesian gradient component spans zero."""
    array = np.asarray(gradients, dtype=float)
    if array.shape != (grid.npts, 3) or not np.all(np.isfinite(array)):
        raise CriticalPointError("grid gradients must have shape (npts, 3)")
    shaped = array.reshape((*grid.shape, 3))
    seeds: list[np.ndarray] = []
    for index in np.ndindex(tuple(item - 1 for item in grid.shape)):
        i, j, k = index
        cell = shaped[i : i + 2, j : j + 2, k : k + 2].reshape(8, 3)
        if np.all(cell.min(axis=0) <= 0.0) and np.all(cell.max(axis=0) >= 0.0):
            seeds.append(
                grid.origin
                + (np.asarray(index, dtype=float) + 0.5) * grid.step
            )
    if not seeds:
        return np.empty((0, 3))
    radius = (
        float(np.linalg.norm(grid.step))
        if merge_radius is None
        else float(merge_radius)
    )
    return _merge_points(np.asarray(seeds), radius)


def _bounds_corners(
    bounds: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if bounds is None:
        return None
    lower, upper = (np.asarray(corner, dtype=float) for corner in bounds)
    if (
        lower.shape != (3,)
        or upper.shape != (3,)
        or not np.all(np.isfinite(lower))
        or not np.all(np.isfinite(upper))
        or not np.all(lower < upper)
    ):
        raise CriticalPointError(
            "bounds must be finite (lower, upper) corners with lower < upper"
        )
    return lower, upper


def _support_value(support: SupportField, point: np.ndarray) -> float:
    try:
        values = np.asarray(support(point[None, :]), dtype=float)
    except CriticalPointError:
        raise
    except (ValueError, ArithmeticError) as exc:
        raise CriticalPointError(
            f"support raised {type(exc).__name__} at {_location(point)}: "
            f"{exc}",
            kind="invalid_field",
        ) from exc
    if values.shape != (1,) or not np.isfinite(values[0]):
        raise CriticalPointError(
            "support must return one finite value per point",
            kind="invalid_field",
        )
    return float(values[0])


def _location(point: np.ndarray) -> str:
    return "(" + ", ".join(f"{value:.6f}" for value in point) + ")"


def refine_critical_point(
    field: FieldGradient,
    seed: np.ndarray,
    *,
    gradient_tolerance: float = 1e-9,
    step_tolerance: float = 1e-6,
    gradient_floor_factor: float = 10.0,
    support: SupportField | None = None,
    support_floor: float = 1e-6,
    support_rtol: float = 1e-6,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    trust_radius: float = 0.25,
    minimum_radius: float = 1e-8,
    max_iterations: int = 50,
    hessian_step: float = 2e-4,
    eigenvalue_tolerance: float = 1e-10,
    hessian_error_factor: float = 10.0,
) -> CriticalPoint:
    """Trust-region Newton refinement from a general three-dimensional seed.

    Parameters
    ----------
    field : FieldGradient
        Callable returning values ``(n,)`` and analytic gradients ``(n, 3)``.
    seed : np.ndarray
        Starting Cartesian position in bohr, shape ``(3,)``.
    gradient_tolerance : float
        Largest accepted gradient norm, unless the resolvable level below is
        larger.
    step_tolerance : float
        Largest accepted remaining Newton step ``|H^-1 g|`` in bohr.
    gradient_floor_factor : float
        Multiple ``c`` of ``eps * ||H||_2 * max(1, |r|)``, the smallest
        gradient norm that the coordinates can resolve, used as a floor
        under ``gradient_tolerance``.
    support : SupportField or None
        Optional non-negative scale field ``support(points) -> values``, for
        example ``rho_dirac`` when refining ``phi_md``. ``None`` applies no
        floor; this is the only choice for an indefinite field without a
        separate scale.
    support_floor : float
        Smallest support value allowed at the seed and after every accepted
        step. Used only when ``support`` is given.
    support_rtol : float
        Largest accepted ``|g| / support`` in inverse bohr. Used only when
        ``support`` is given.
    bounds : tuple of np.ndarray or None
        Optional ``(lower, upper)`` box corners in bohr. The seed and every
        accepted step must lie inside.
    trust_radius : float
        Largest Newton step in bohr.
    minimum_radius : float
        Smallest trial step in bohr before the search counts as stalled, and
        the lower limit of the reported position uncertainty.
    max_iterations : int
        Largest number of accepted Newton steps.
    hessian_step : float
        Coarse finite-difference step of ``numerical_hessian``.
    eigenvalue_tolerance : float
        Relative eigenvalue threshold, multiplied by ``max(1, max |lambda|)``.
    hessian_error_factor : float
        Multiple ``k`` of the Hessian ``max_error`` below which an eigenvalue
        has no resolved sign.

    Returns
    -------
    CriticalPoint
        The refined point with its Hessian, uncertainty and classification.
        ``uncertainty`` is the largest of the last accepted step, the
        remaining Newton step ``|H^-1 g|`` and the lower limit
        ``minimum_radius``. An exact seed therefore reports
        ``max(|H^-1 g|, minimum_radius)``; the uncertainty is infinite only
        when the Hessian is singular.

    Raises
    ------
    CriticalPointError
        With ``kind`` set to ``invalid_input`` for an invalid seed or
        option; ``invalid_field`` when ``field`` or ``support`` returns a
        wrong shape or a non-finite value, or raises ``ValueError`` or
        ``ArithmeticError`` (chained as the cause); ``singular_hessian``,
        ``stalled`` or ``max_iterations`` when the Newton search fails; and
        ``left_bounds`` or ``below_support_floor`` when the seed or an
        accepted step leaves ``bounds`` or falls below ``support_floor``.
        Search messages report the position, the gradient norm, the Newton
        step and the smallest ``|lambda|``.

    Notes
    -----
    A point is accepted only when ``|H^-1 g| <= step_tolerance`` and
    ``|g| <= max(gradient_tolerance, c * eps * ||H||_2 * max(1, |r|))``,
    and, with ``support``, when ``|g| / support <= support_rtol``. The
    floor is the resolvable gradient: coordinates are quantised at about
    ``eps * max(1, |r|)``, so near a heavy nucleus, where ``||H||_2`` reaches
    1e8 or more, ``|g|`` cannot fall below about ``eps * ||H||_2 * |r|``
    and an absolute ``gradient_tolerance`` would be unreachable. Measured
    over the 27 points within one ulp of converged nuclear maxima of
    H2O, C3H6, P4, HBr and HI, ``|g|`` stayed below 1.1 times that level,
    so the default ``c = 10`` leaves a margin of about 9. These criteria
    are checked before every step, so a trust-region stall happens only at
    a point that fails them and is reported as ``stalled``. The
    Newton-step criterion remains the primary test. It rejects
    exponential tails without a floor: for ``f ~ exp(-a r)`` the remaining
    step is ``|H^-1 g| = 1/a`` at any distance, although ``|g|`` itself falls
    below any absolute tolerance. A molecular density decays with
    ``a = 2 sqrt(2 I)`` for ionization energy ``I``, so ``1/a`` is about 0.4
    to 1 bohr, five orders above the default ``step_tolerance``.
    At a nondegenerate critical point ``|H^-1 g|`` estimates the remaining
    position error.

    An eigenvalue counts toward rank and signature only when
    ``|lambda| > max(eigenvalue_tolerance * scale, k * max_error)``. Weyl's
    inequality bounds the eigenvalue shift of a 3x3 symmetric error matrix
    by three times its largest entry, and ``max_error`` is an estimate rather
    than a bound: with noise-dominated gradients the extrapolated entries
    carry about 3.6 times the noise of ``extrapolated - fine``. The default
    ``k = 10`` is the Weyl factor 3 times a safety factor of about 3. A point
    with an unresolved eigenvalue is classified ``degenerate``.
    """
    point = np.asarray(seed, dtype=float).copy()
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise CriticalPointError(
            "seed must be one finite Cartesian point", kind="invalid_input"
        )
    radius = float(trust_radius)
    if radius <= 0.0 or minimum_radius <= 0.0 or minimum_radius > radius:
        raise CriticalPointError(
            "invalid trust-region radii", kind="invalid_input"
        )
    for tolerance in (gradient_tolerance, step_tolerance):
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise CriticalPointError(
                "gradient and step tolerances must be finite and positive",
                kind="invalid_input",
            )
    if not np.isfinite(gradient_floor_factor) or gradient_floor_factor < 0.0:
        raise CriticalPointError(
            "gradient_floor_factor must be finite and non-negative",
            kind="invalid_input",
        )
    if support is not None and not (
        np.isfinite(support_floor)
        and support_floor >= 0.0
        and np.isfinite(support_rtol)
        and support_rtol > 0.0
    ):
        raise CriticalPointError(
            "support_floor must be finite and non-negative and support_rtol "
            "finite and positive",
            kind="invalid_input",
        )
    _check_band(eigenvalue_tolerance, hessian_error_factor)
    corners = _bounds_corners(bounds)

    def check_location(where: np.ndarray) -> float | None:
        if corners is not None and not (
            np.all(where >= corners[0]) and np.all(where <= corners[1])
        ):
            raise CriticalPointError(
                f"critical-point search left the bounds at {_location(where)}",
                kind="left_bounds",
            )
        if support is None:
            return None
        scale = _support_value(support, where)
        if scale < support_floor:
            raise CriticalPointError(
                f"support {scale:.3e} fell below the floor "
                f"{support_floor:.1e} at {_location(where)}",
                kind="below_support_floor",
            )
        return scale

    scale = check_location(point)
    last_correction = 0.0
    iterations = 0
    while True:
        _, gradients = _evaluate(field, point[None, :])
        gradient = gradients[0]
        norm = float(np.linalg.norm(gradient))
        hessian = numerical_hessian(field, point, step=hessian_step)
        newton_norm = _newton_step_norm(hessian.matrix, gradient)
        resolvable = (
            gradient_floor_factor
            * _EPS
            * float(np.max(np.abs(hessian.eigenvalues)))
            * max(1.0, float(np.linalg.norm(point)))
        )
        gradient_limit = max(gradient_tolerance, resolvable)
        converged = norm <= gradient_limit and newton_norm <= step_tolerance
        if scale is not None:
            converged = converged and norm <= support_rtol * scale
        if converged:
            return _record(
                field,
                point,
                position_uncertainty=max(last_correction, minimum_radius),
                hessian_step=hessian_step,
                eigenvalue_tolerance=eigenvalue_tolerance,
                hessian_error_factor=hessian_error_factor,
                method="trust_region_newton",
                iterations=iterations,
                hessian=hessian,
            )
        state = (
            f"at {_location(point)} with |g|={norm:.3e} "
            f"(limit {gradient_limit:.3e}), |H^-1 g|={newton_norm:.3e}, "
            f"min |lambda|={np.min(np.abs(hessian.eigenvalues)):.3e}"
        )
        if iterations >= max_iterations:
            raise CriticalPointError(
                f"critical-point search exceeded max_iterations {state}",
                kind="max_iterations",
            )
        try:
            correction = np.linalg.solve(hessian.matrix, -gradient)
        except np.linalg.LinAlgError as exc:
            raise CriticalPointError(
                f"singular Hessian during Newton search {state}",
                kind="singular_hessian",
            ) from exc
        correction_norm = float(np.linalg.norm(correction))
        if correction_norm > radius:
            correction *= radius / correction_norm
        accepted = False
        trial = correction.copy()
        trial_radius = radius
        while trial_radius >= minimum_radius:
            candidate = point + trial
            _, candidate_gradient = _evaluate(field, candidate[None, :])
            if np.linalg.norm(candidate_gradient[0]) < norm:
                point = candidate
                last_correction = float(np.linalg.norm(trial))
                radius = min(trust_radius, 1.5 * trial_radius)
                accepted = True
                break
            trial *= 0.5
            trial_radius *= 0.5
        if not accepted:
            raise CriticalPointError(
                f"trust-region search stalled {state}", kind="stalled"
            )
        iterations += 1
        scale = check_location(point)


def search_critical_points(
    field: FieldGradient,
    seeds: np.ndarray,
    *,
    merge_radius: float = 1e-6,
    **refinement_options,
) -> tuple[CriticalPoint, ...]:
    """Refine and position-deduplicate an explicit set of 3D seeds.

    The search is strict: the first seed whose refinement fails raises its
    ``CriticalPointError`` and no partial result is returned. Callers that
    need a record of failed seeds must refine the seeds one at a time.
    ``refinement_options`` are passed to ``refine_critical_point``.
    """
    candidates = np.asarray(seeds, dtype=float)
    if candidates.ndim != 2 or candidates.shape[1] != 3:
        raise CriticalPointError("seeds must have shape (n, 3)")
    records: list[CriticalPoint] = []
    for seed in candidates:
        record = refine_critical_point(field, seed, **refinement_options)
        if all(
            np.linalg.norm(record.coordinates - prior.coordinates)
            > merge_radius
            for prior in records
        ):
            records.append(record)
    return tuple(records)


SEED_KINDS = ("nuclei", "pairs", "triangles", "tetrahedra", "rings")


@dataclass(slots=True, frozen=True)
class StructuralSeeds:
    """Geometric critical-point seeds built from a cutoff graph of atoms.

    Two atoms are bonded in the cutoff graph when their distance is below
    ``scale * (r_i + r_j)``. Each array has shape ``(m, 3)`` in bohr.
    """

    nuclei: np.ndarray
    pairs: np.ndarray
    triangles: np.ndarray
    tetrahedra: np.ndarray
    rings: np.ndarray
    edges: tuple[tuple[int, int], ...]
    cycles: tuple[tuple[int, ...], ...]

    def select(self, kinds: Iterable[str] = SEED_KINDS) -> np.ndarray:
        """Concatenate the seeds of the requested kinds in ``SEED_KINDS``."""
        chosen = tuple(kinds)
        unknown = set(chosen) - set(SEED_KINDS)
        if unknown:
            raise CriticalPointError(f"unknown seed kinds {sorted(unknown)}")
        arrays = [getattr(self, kind) for kind in SEED_KINDS if kind in chosen]
        return np.vstack([np.empty((0, 3)), *arrays])


def _centroids(
    coordinates: np.ndarray, groups: Iterable[tuple[int, ...]]
) -> np.ndarray:
    members = [coordinates[list(group)].mean(axis=0) for group in groups]
    return np.asarray(members, dtype=float).reshape(-1, 3)


def _shortest_path_tree(
    adjacency: list[list[int]], root: int
) -> dict[int, int]:
    parent = {root: root}
    queue = deque([root])
    while queue:
        vertex = queue.popleft()
        for neighbour in adjacency[vertex]:
            if neighbour not in parent:
                parent[neighbour] = vertex
                queue.append(neighbour)
    return parent


def _path_to_root(parent: dict[int, int], vertex: int) -> list[int]:
    path = [vertex]
    while parent[path[-1]] != path[-1]:
        path.append(parent[path[-1]])
    return path


def _minimum_cycle_basis(
    count: int, edges: tuple[tuple[int, int], ...]
) -> list[tuple[int, ...]]:
    """Return a minimum cycle basis by member count.

    Horton's candidate set (a shortest path from every root to both ends of
    every edge) contains a minimum cycle basis; candidates are taken in
    order of size and kept when independent over GF(2).
    """
    adjacency: list[list[int]] = [[] for _ in range(count)]
    for first, second in edges:
        adjacency[first].append(second)
        adjacency[second].append(first)
    edge_bits = {
        frozenset(edge): 1 << index for index, edge in enumerate(edges)
    }
    components = sum(
        1
        for root in range(count)
        if min(_shortest_path_tree(adjacency, root)) == root
    )
    dimension = len(edges) - count + components
    candidates: dict[int, tuple[int, ...]] = {}
    for root in range(count):
        parent = _shortest_path_tree(adjacency, root)
        for first, second in edges:
            if first not in parent:
                continue
            to_first = _path_to_root(parent, first)
            to_second = _path_to_root(parent, second)
            if set(to_first) & set(to_second) != {root}:
                continue
            cycle = tuple(reversed(to_first)) + tuple(to_second[:-1])
            if len(cycle) < 3:
                continue
            bits = 0
            for index, vertex in enumerate(cycle):
                bits ^= edge_bits[frozenset((vertex, cycle[index - 1]))]
            candidates.setdefault(bits, cycle)
    basis: dict[int, int] = {}
    cycles: list[tuple[int, ...]] = []
    for bits, cycle in sorted(
        candidates.items(), key=lambda item: (len(item[1]), item[1])
    ):
        vector = bits
        while vector:
            pivot = vector.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = vector
                cycles.append(cycle)
                break
            vector ^= basis[pivot]
        if len(cycles) == dimension:
            break
    return cycles


def structural_seeds(
    atom_coords: np.ndarray,
    radii: np.ndarray,
    *,
    scale: float = 1.3,
    max_ring_size: int = 8,
) -> StructuralSeeds:
    """Build nuclear, pair, triangle, tetrahedron and ring seeds.

    Parameters
    ----------
    atom_coords : np.ndarray
        Atomic positions in bohr, shape ``(n, 3)``.
    radii : np.ndarray
        Atomic radii in bohr, shape ``(n,)``.
    scale : float
        Two atoms are bonded when closer than ``scale * (r_i + r_j)``.
    max_ring_size : int
        Largest member count of a ring in the minimum cycle basis that is
        seeded at its centroid.

    Returns
    -------
    StructuralSeeds
        Nuclei, pair midpoints, and the centroids of triangles, tetrahedra
        (3- and 4-cliques of the cutoff graph) and of the rings of a minimum
        cycle basis.

    Raises
    ------
    CriticalPointError
        If the coordinates, radii or options are invalid.
    """
    coordinates = np.asarray(atom_coords, dtype=float)
    sizes = np.asarray(radii, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 3
        or coordinates.shape[0] == 0
        or not np.all(np.isfinite(coordinates))
    ):
        raise CriticalPointError(
            "atom_coords must be finite with shape (n, 3)"
        )
    if sizes.shape != (coordinates.shape[0],) or not np.all(
        np.isfinite(sizes) & (sizes > 0.0)
    ):
        raise CriticalPointError("radii must be finite, positive, shape (n,)")
    if not np.isfinite(scale) or scale <= 0.0:
        raise CriticalPointError("scale must be finite and positive")
    if isinstance(max_ring_size, bool) or not isinstance(max_ring_size, int):
        raise CriticalPointError("max_ring_size must be an integer")
    count = coordinates.shape[0]
    distances = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :], axis=2
    )
    bonded = distances < scale * (sizes[:, None] + sizes[None, :])
    np.fill_diagonal(bonded, False)
    neighbours = [set(np.flatnonzero(row).tolist()) for row in bonded]
    edges = tuple(
        (first, second)
        for first in range(count)
        for second in sorted(neighbours[first])
        if second > first
    )
    triangles = [
        (first, second, third)
        for first, second in edges
        for third in sorted(neighbours[first] & neighbours[second])
        if third > second
    ]
    tetrahedra = [
        (*triangle, fourth)
        for triangle in triangles
        for fourth in sorted(
            neighbours[triangle[0]]
            & neighbours[triangle[1]]
            & neighbours[triangle[2]]
        )
        if fourth > triangle[2]
    ]
    cycles = tuple(
        cycle
        for cycle in _minimum_cycle_basis(count, edges)
        if len(cycle) <= max_ring_size
    )
    return StructuralSeeds(
        nuclei=coordinates.copy(),
        pairs=_centroids(coordinates, edges),
        triangles=_centroids(coordinates, triangles),
        tetrahedra=_centroids(coordinates, tetrahedra),
        rings=_centroids(coordinates, cycles),
        edges=edges,
        cycles=cycles,
    )


def covalent_radii(mol) -> np.ndarray:
    """Return PySCF covalent radii in bohr for the atoms of ``mol``.

    Elements are taken from the atom symbols, so ECP atoms keep the radius
    of their element.
    """
    numbers = [
        elements.charge(mol.atom_pure_symbol(index))
        for index in range(mol.natm)
    ]
    return np.asarray(pyscf_radii.COVALENT[numbers], dtype=float)


def molecular_structural_seeds(mol, *, scale: float = 1.3) -> StructuralSeeds:
    """Build ``structural_seeds`` from a PySCF molecule in bohr."""
    return structural_seeds(
        mol.atom_coords(unit="Bohr"), covalent_radii(mol), scale=scale
    )


class CriticalPointCounts(NamedTuple):
    """Nondegenerate critical points by type, in Bader's ``n, b, r, c``.

    ``n`` counts attractors (3,-3), ``b`` bond (3,-1), ``r`` ring (3,+1) and
    ``c`` cage (3,+3) critical points.
    """

    n: int
    b: int
    r: int
    c: int


@dataclass(slots=True, frozen=True)
class SeedFailure:
    """A seed whose refinement raised ``CriticalPointError``.

    ``kind`` is the error's ``kind``. The ``BENIGN_FAILURE_KINDS``,
    ``left_bounds`` and ``below_support_floor``, mean only that the search
    from this seed found no critical point inside the box or above the
    support floor. The other kinds are refinement failures.
    """

    seed: np.ndarray
    kind: FailureKind
    message: str

    @property
    def benign(self) -> bool:
        """Whether the failure only means no critical point was reached."""
        return self.kind in BENIGN_FAILURE_KINDS


@dataclass(slots=True, frozen=True)
class CriticalPointTopology:
    """Critical points of one field and their Poincaré–Hopf check.

    ``poincare_hopf`` is ``n - b + r - c`` over the nondegenerate points in
    ``bounds``. Its target comes from the boundary of the box: the index of a
    critical point is ``sign det H``, and if the gradient points inward at
    every sampled boundary point the indices of ``-grad f`` sum to the Euler
    characteristic 1, so ``n - b + r - c = 1``. If it points outward
    everywhere, as for a field approaching zero from below, the target is
    -1. A mixed boundary gives no target (``None``). A sample with an
    exactly zero normal gradient, as where the field underflows with a
    large ``boundary_padding``, counts as neither inward nor outward and
    so also gives ``None``.

    ``poincare_hopf_satisfied`` requires a target, no degenerate point, and
    ``poincare_hopf == poincare_hopf_target``. Agreement is necessary but
    not sufficient for completeness: a missing ring and a missing cage, or
    a missing bond and a missing ring, cancel. The completeness check is a
    grid sweep, passing ``grid_candidate_seeds`` as ``extra_seeds`` and
    confirming that no point is added.

    A non-empty ``refinement_failures`` is a reason to distrust the counts
    even when the check is satisfied: a seed that stalled or ran out of
    iterations may lie next to a critical point that was never refined.
    Benign failures, a seed that left the box or fell below the support
    floor, do not carry that warning.

    Attributes
    ----------
    points : tuple of CriticalPoint
        Unique refined points, attractors, bonds, rings, cages and then
        degenerate points, each group sorted by coordinates.
    counts : CriticalPointCounts
        Nondegenerate points by type.
    poincare_hopf : int
        ``n - b + r - c``.
    poincare_hopf_target : int or None
        1, -1, or ``None`` for a mixed boundary.
    poincare_hopf_satisfied : bool
        Whether the check holds as defined above.
    boundary_inward_fraction : float
        Fraction of boundary samples where the gradient points inward.
    degenerate : tuple of int
        Indices into ``points`` of points with an unresolved eigenvalue.
    suspect : tuple of tuple of int
        Index pairs of same-classification points closer than the suspect
        radius but farther apart than the merge radius.
    failed_seeds : tuple of SeedFailure
        Every seed whose refinement failed, benign or not.
    nuclear_displacements : np.ndarray
        Distance in bohr from each nucleus to the attractor refined from it,
        or NaN if that refinement failed or did not end at an attractor.
    bounds : tuple of np.ndarray
        The ``(lower, upper)`` box used for refinement and the boundary.
    """

    points: tuple[CriticalPoint, ...]
    counts: CriticalPointCounts
    poincare_hopf: int
    poincare_hopf_target: int | None
    poincare_hopf_satisfied: bool
    boundary_inward_fraction: float
    degenerate: tuple[int, ...]
    suspect: tuple[tuple[int, int], ...]
    failed_seeds: tuple[SeedFailure, ...]
    nuclear_displacements: np.ndarray
    bounds: tuple[np.ndarray, np.ndarray]

    @property
    def refinement_failures(self) -> tuple[SeedFailure, ...]:
        """Failed seeds whose kind is not benign."""
        return tuple(
            failure for failure in self.failed_seeds if not failure.benign
        )


_TYPE_ORDER = {
    "attractor_(3,-3)": 0,
    "bond_(3,-1)": 1,
    "ring_(3,+1)": 2,
    "cage_(3,+3)": 3,
}


def _boundary_flux(
    field: FieldGradient,
    corners: tuple[np.ndarray, np.ndarray],
    samples: int,
) -> tuple[float, int | None]:
    """Return the inward fraction and Poincaré–Hopf target of the box.

    The gradient is sampled at cell-centred points on each face. A sample
    whose normal gradient is exactly zero, as where the field underflows
    far from the atoms with a large ``boundary_padding``, counts as neither
    inward nor outward, so the target becomes ``None``.
    """
    lower, upper = corners
    fractions = (np.arange(samples) + 0.5) / samples
    first, second = (
        grid.ravel() for grid in np.meshgrid(fractions, fractions)
    )
    points: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    for axis in range(3):
        others = [other for other in range(3) if other != axis]
        for face, sign in ((lower, -1.0), (upper, 1.0)):
            sample = np.empty((first.size, 3))
            sample[:, axis] = face[axis]
            for fraction, other in zip((first, second), others):
                sample[:, other] = lower[other] + fraction * (
                    upper[other] - lower[other]
                )
            normal = np.zeros_like(sample)
            normal[:, axis] = sign
            points.append(sample)
            normals.append(normal)
    _, gradients = _evaluate(field, np.vstack(points))
    flux = np.sum(gradients * np.vstack(normals), axis=1)
    inward = float(np.mean(flux < 0.0))
    if inward == 1.0:
        return inward, 1
    if np.all(flux > 0.0):
        return inward, -1
    return inward, None


def critical_point_topology(
    field: FieldGradient,
    atom_coords: np.ndarray,
    radii: np.ndarray,
    *,
    support: SupportField | None,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    extra_seeds: np.ndarray | None = None,
    scale: float = 1.3,
    seed_kinds: Iterable[str] = SEED_KINDS,
    nuclear_trust_radius: float = 0.05,
    merge_radius: float = 1e-4,
    suspect_radius: float = 0.05,
    boundary_padding: float = 4.0,
    boundary_samples: int = 16,
    max_rounds: int = 10,
    **refinement_options,
) -> CriticalPointTopology:
    """Refine structural seeds of one field and check Poincaré–Hopf.

    Nuclei are refined with ``trust_radius=nuclear_trust_radius`` and never
    snapped to the nuclear position. The other structural seeds and
    ``extra_seeds`` are refined next. Every attractor not reached from a
    nucleus becomes a new site, and the seeds involving it are refined,
    until no new attractor appears. A cage pass then seeds the midpoints of
    all pairs of refined ring points and the molecular centroid, repeating
    while new rings appear. Failed seeds are recorded as ``SeedFailure``,
    not raised; this includes a ``ValueError`` or ``ArithmeticError`` from
    the field during a refinement, recorded as ``invalid_field``. Such an
    error while sampling the boundary belongs to no seed and is raised as
    ``CriticalPointError`` with ``kind="invalid_field"``.

    Parameters
    ----------
    field : FieldGradient
        Callable returning values ``(n,)`` and analytic gradients ``(n, 3)``.
        ``rho_dirac`` and ``phi_md`` are refined by separate calls.
    atom_coords : np.ndarray
        Atomic positions in bohr, shape ``(n, 3)``.
    radii : np.ndarray
        Atomic radii in bohr for the cutoff graph, shape ``(n,)``.
    support : SupportField or None
        Required. Scale field for the floor and the relative gradient test
        of ``refine_critical_point``, or ``None`` for no floor.
    bounds : tuple of np.ndarray or None
        ``(lower, upper)`` box; defaults to the atom box padded by
        ``boundary_padding``.
    extra_seeds : np.ndarray or None
        Additional seeds, shape ``(m, 3)``, such as ``grid_candidate_seeds``.
    scale : float
        Cutoff-graph scale of ``structural_seeds``.
    seed_kinds : iterable of str
        Structural seed kinds to use, a subset of ``SEED_KINDS``.
    nuclear_trust_radius : float
        Trust radius in bohr for refinement from the nuclei.
    merge_radius : float
        Points of the same classification closer than this are one point.
        At most 1e-4 bohr.
    suspect_radius : float
        Same-classification pairs closer than this are flagged ``suspect``.
    boundary_padding : float
        Padding in bohr of the default box.
    boundary_samples : int
        Samples per edge of each box face for the boundary target.
    max_rounds : int
        Largest number of seeding rounds.
    **refinement_options
        Further options of ``refine_critical_point``.

    Returns
    -------
    CriticalPointTopology
        The points and the Poincaré–Hopf report.

    Raises
    ------
    CriticalPointError
        If an input is invalid or seeding does not settle in ``max_rounds``.
    """
    coordinates = np.asarray(atom_coords, dtype=float)
    seeds = structural_seeds(coordinates, radii, scale=scale)
    sizes = np.asarray(radii, dtype=float)
    kinds = tuple(seed_kinds)
    unknown = set(kinds) - set(SEED_KINDS)
    if unknown:
        raise CriticalPointError(f"unknown seed kinds {sorted(unknown)}")
    if not np.isfinite(merge_radius) or not 0.0 < merge_radius <= 1e-4:
        raise CriticalPointError("merge_radius must be in (0, 1e-4] bohr")
    if not np.isfinite(suspect_radius) or suspect_radius <= merge_radius:
        raise CriticalPointError("suspect_radius must exceed merge_radius")
    if not np.isfinite(nuclear_trust_radius) or nuclear_trust_radius <= 0.0:
        raise CriticalPointError("nuclear_trust_radius must be positive")
    if not np.isfinite(boundary_padding) or boundary_padding <= 0.0:
        raise CriticalPointError("boundary_padding must be positive")
    if (
        isinstance(boundary_samples, bool)
        or not isinstance(boundary_samples, int)
        or boundary_samples < 1
    ):
        raise CriticalPointError("boundary_samples must be a positive integer")
    if (
        isinstance(max_rounds, bool)
        or not isinstance(max_rounds, int)
        or max_rounds < 1
    ):
        raise CriticalPointError("max_rounds must be a positive integer")
    extra = np.empty((0, 3))
    if extra_seeds is not None:
        extra = np.asarray(extra_seeds, dtype=float)
        if extra.ndim != 2 or extra.shape[1] != 3:
            raise CriticalPointError("extra_seeds must have shape (m, 3)")
    corners = _bounds_corners(bounds) or (
        coordinates.min(axis=0) - boundary_padding,
        coordinates.max(axis=0) + boundary_padding,
    )
    options = {**refinement_options, "support": support, "bounds": corners}

    records: list[CriticalPoint] = []
    failures: list[SeedFailure] = []
    tried = np.empty((0, 3))

    def untried(candidates: np.ndarray) -> np.ndarray:
        nonlocal tried
        fresh: list[np.ndarray] = []
        for candidate in candidates:
            known = np.vstack([tried, *fresh]) if fresh else tried
            if not np.any(np.linalg.norm(known - candidate, axis=1) <= 1e-10):
                fresh.append(candidate)
        result = np.asarray(fresh, dtype=float).reshape(-1, 3)
        tried = np.vstack((tried, result))
        return result

    def refine(seed: np.ndarray, **overrides) -> int | None:
        try:
            record = refine_critical_point(
                field, seed, **{**options, **overrides}
            )
        except CriticalPointError as exc:
            failures.append(SeedFailure(seed.copy(), exc.kind, str(exc)))
            return None
        for index, prior in enumerate(records):
            if (
                prior.classification == record.classification
                and np.linalg.norm(prior.coordinates - record.coordinates)
                <= merge_radius
            ):
                return index
        records.append(record)
        return len(records) - 1

    nuclear_records: list[int | None] = [None] * coordinates.shape[0]
    if "nuclei" in kinds:
        untried(coordinates)
        for atom, nucleus in enumerate(coordinates):
            nuclear_records[atom] = refine(
                nucleus, trust_radius=nuclear_trust_radius
            )
    sites = list(coordinates)
    site_radii = list(sizes)
    site_records = {index for index in nuclear_records if index is not None}
    structural = tuple(kind for kind in kinds if kind != "nuclei")
    pending = untried(np.vstack((seeds.select(structural), extra)))
    for _ in range(max_rounds):
        for seed in pending:
            refine(seed)
        new_sites = [
            index
            for index, record in enumerate(records)
            if record.classification == "attractor_(3,-3)"
            and index not in site_records
        ]
        if new_sites:
            for index in new_sites:
                position = records[index].coordinates
                nearest = int(
                    np.argmin(np.linalg.norm(coordinates - position, axis=1))
                )
                sites.append(position)
                site_radii.append(float(sizes[nearest]))
                site_records.add(index)
            pending = untried(
                structural_seeds(
                    np.asarray(sites), np.asarray(site_radii), scale=scale
                ).select(structural)
            )
            continue
        rings = [
            record.coordinates
            for record in records
            if record.classification == "ring_(3,+1)"
        ]
        cage_seeds = [coordinates.mean(axis=0)]
        for first in range(len(rings)):
            for second in range(first + 1, len(rings)):
                cage_seeds.append(0.5 * (rings[first] + rings[second]))
        pending = untried(np.asarray(cage_seeds))
        if not pending.size:
            break
    else:
        raise CriticalPointError(
            f"critical-point seeding did not settle in {max_rounds} rounds",
            kind="max_iterations",
        )

    order = sorted(
        range(len(records)),
        key=lambda index: (
            _TYPE_ORDER.get(records[index].classification, 4),
            records[index].classification,
            tuple(records[index].coordinates),
        ),
    )
    points = tuple(records[index] for index in order)
    displacements = np.full(coordinates.shape[0], np.nan)
    for atom, record_index in enumerate(nuclear_records):
        if record_index is not None and (
            records[record_index].classification == "attractor_(3,-3)"
        ):
            displacements[atom] = np.linalg.norm(
                records[record_index].coordinates - coordinates[atom]
            )
    kinds_found = [point.classification for point in points]
    counts = CriticalPointCounts(
        *(kinds_found.count(name) for name in _TYPE_ORDER)
    )
    degenerate = tuple(
        index
        for index, name in enumerate(kinds_found)
        if name not in _TYPE_ORDER
    )
    suspect: list[tuple[int, int]] = []
    for first in range(len(points)):
        for second in range(first + 1, len(points)):
            distance = np.linalg.norm(
                points[first].coordinates - points[second].coordinates
            )
            if (
                kinds_found[first] == kinds_found[second]
                and merge_radius < distance < suspect_radius
            ):
                suspect.append((first, second))
    inward, target = _boundary_flux(field, corners, boundary_samples)
    value = counts.n - counts.b + counts.r - counts.c
    return CriticalPointTopology(
        points=points,
        counts=counts,
        poincare_hopf=value,
        poincare_hopf_target=target,
        poincare_hopf_satisfied=(
            target is not None and not degenerate and value == target
        ),
        boundary_inward_fraction=inward,
        degenerate=degenerate,
        suspect=tuple(suspect),
        failed_seeds=tuple(failures),
        nuclear_displacements=displacements,
        bounds=corners,
    )


def _merge_points(points: np.ndarray, radius: float) -> np.ndarray:
    if not np.isfinite(radius) or radius <= 0.0:
        raise CriticalPointError("merge radius must be finite and positive")
    remaining = points.copy()
    centers: list[np.ndarray] = []
    while remaining.shape[0]:
        member = np.linalg.norm(remaining - remaining[0], axis=1) <= radius
        centers.append(remaining[member].mean(axis=0))
        remaining = remaining[~member]
    return np.stack(centers)


__all__ = [
    "BENIGN_FAILURE_KINDS",
    "FAILURE_KINDS",
    "SEED_KINDS",
    "CriticalPoint",
    "CriticalPointCounts",
    "CriticalPointError",
    "CriticalPointTopology",
    "FailureKind",
    "HessianEstimate",
    "SeedFailure",
    "StructuralSeeds",
    "covalent_radii",
    "critical_point_topology",
    "find_axis_brackets",
    "grid_candidate_seeds",
    "molecular_structural_seeds",
    "numerical_hessian",
    "refine_axis_root",
    "refine_critical_point",
    "search_critical_points",
    "structural_seeds",
]
