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
from typing import Callable

import numpy as np
from pyscf.data import elements
from pyscf.data import radii as pyscf_radii

from paim4c.grid import CubeGrid


FieldGradient = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
SupportField = Callable[[np.ndarray], np.ndarray]


class CriticalPointError(ValueError):
    """A critical point could not be bracketed or refined reliably."""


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
    values, gradients = field(np.asarray(points, dtype=float))
    values = np.asarray(values, dtype=float)
    gradients = np.asarray(gradients, dtype=float)
    if values.shape != (points.shape[0],) or gradients.shape != points.shape:
        raise CriticalPointError(
            "field must return value shape (n,) and gradient shape (n, 3)"
        )
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(gradients)):
        raise CriticalPointError("field returned NaN or infinity")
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
    """Return ``|H^-1 g|``; infinite if ``H`` has an exactly zero eigenvalue."""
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
    values = np.asarray(support(point[None, :]), dtype=float)
    if values.shape != (1,) or not np.isfinite(values[0]):
        raise CriticalPointError(
            "support must return one finite value per point"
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
        Largest accepted gradient norm.
    step_tolerance : float
        Largest accepted remaining Newton step ``|H^-1 g|`` in bohr.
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
        If the input is invalid, the Hessian is singular, the trust region
        stalls, the iteration limit is reached, or a point leaves ``bounds``
        or falls below ``support_floor``. Messages report the position, the
        gradient norm, the Newton step and the smallest ``|lambda|``.

    Notes
    -----
    A point is accepted only when ``|g| <= gradient_tolerance`` and
    ``|H^-1 g| <= step_tolerance``, and, with ``support``, when
    ``|g| / support <= support_rtol``. The Newton-step criterion rejects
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
        raise CriticalPointError("seed must be one finite Cartesian point")
    radius = float(trust_radius)
    if radius <= 0.0 or minimum_radius <= 0.0 or minimum_radius > radius:
        raise CriticalPointError("invalid trust-region radii")
    for tolerance in (gradient_tolerance, step_tolerance):
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise CriticalPointError(
                "gradient and step tolerances must be finite and positive"
            )
    if support is not None and not (
        np.isfinite(support_floor)
        and support_floor >= 0.0
        and np.isfinite(support_rtol)
        and support_rtol > 0.0
    ):
        raise CriticalPointError(
            "support_floor must be finite and non-negative and support_rtol "
            "finite and positive"
        )
    _check_band(eigenvalue_tolerance, hessian_error_factor)
    corners = _bounds_corners(bounds)

    def check_location(where: np.ndarray) -> float | None:
        if corners is not None and not (
            np.all(where >= corners[0]) and np.all(where <= corners[1])
        ):
            raise CriticalPointError(
                f"critical-point search left the bounds at {_location(where)}"
            )
        if support is None:
            return None
        scale = _support_value(support, where)
        if scale < support_floor:
            raise CriticalPointError(
                f"support {scale:.3e} fell below the floor "
                f"{support_floor:.1e} at {_location(where)}"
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
        converged = (
            norm <= gradient_tolerance and newton_norm <= step_tolerance
        )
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
            f"at {_location(point)} with |g|={norm:.3e}, "
            f"|H^-1 g|={newton_norm:.3e}, "
            f"min |lambda|={np.min(np.abs(hessian.eigenvalues)):.3e}"
        )
        if iterations >= max_iterations:
            raise CriticalPointError(
                f"critical-point search exceeded max_iterations {state}"
            )
        try:
            correction = np.linalg.solve(hessian.matrix, -gradient)
        except np.linalg.LinAlgError as exc:
            raise CriticalPointError(
                f"singular Hessian during Newton search {state}"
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
            raise CriticalPointError(f"trust-region search stalled {state}")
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
    "SEED_KINDS",
    "CriticalPoint",
    "CriticalPointError",
    "HessianEstimate",
    "StructuralSeeds",
    "covalent_radii",
    "find_axis_brackets",
    "grid_candidate_seeds",
    "molecular_structural_seeds",
    "numerical_hessian",
    "refine_axis_root",
    "refine_critical_point",
    "search_critical_points",
    "structural_seeds",
]
