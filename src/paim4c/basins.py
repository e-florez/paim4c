"""Grid-based Bader basin assignment.

``assign_basins`` is the fast on-grid method (Henkelman 2006): every
point steps to the neighbor with the largest distance-weighted
increase; pointer doubling resolves all paths at once. It carries a
lattice bias of a few millielectrons (see studies/NOTES.md).

``assign_basins_neargrid`` adds the Tang-Sanville-Henkelman (2009)
correction: after the on-grid pass, every basin-boundary point is
re-walked along the true central-difference gradient with an
accumulated fractional-step correction, and the refinement is
iterated until the boundary stops moving.

Fields with small negative far-tail values (phi^MD, contract clause
C4/F3) are handled without clamping.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from itertools import product
from typing import Literal

import numpy as np

from paim4c.grid import CubeGrid


class BasinError(ValueError):
    """Base class for invalid or numerically unresolved basin input."""


class NonFiniteFieldError(BasinError):
    """The basin field contains NaN or infinity."""


class PlateauError(BasinError):
    """Strict ascent terminates on one or more non-isolated plateaus."""

    def __init__(self, roots: np.ndarray):
        self.roots = np.asarray(roots, dtype=np.int64)
        super().__init__(
            f"field contains {self.roots.size} plateau terminal points; "
            "select plateau_policy='unresolved' to classify them"
        )


class DegenerateSurfaceError(BasinError):
    """A surface-flux denominator is zero or numerically vacuous."""


class AscentStatus(IntEnum):
    """Terminal state of an analytic-gradient trajectory."""

    CAPTURED = 0
    FLAT = 1
    NONFINITE = 2
    STALLED = 3
    MAX_STEPS = 4


@dataclass(slots=True, frozen=True)
class BasinResult:
    """Basin assignment on a grid.

    Attributes
    ----------
    labels : np.ndarray
        Basin index per grid point, shape (npts,), C order.
    maxima : np.ndarray
        Flat grid indices of the basin maxima, shape (nbasins,).
    attractor_positions : np.ndarray
        Cartesian positions of the isolated maxima, shape (nbasins, 3).
    attractor_values : np.ndarray
        Field value at every isolated maximum.
    plateau_roots : np.ndarray
        Flat terminal indices classified as unresolved plateaus.
    """

    labels: np.ndarray
    maxima: np.ndarray
    attractor_positions: np.ndarray | None = None
    attractor_values: np.ndarray | None = None
    plateau_roots: np.ndarray | None = None

    @property
    def unresolved_mask(self) -> np.ndarray:
        """Grid points whose strict-ascent endpoint is unresolved."""
        return self.labels < 0


@dataclass(slots=True, frozen=True)
class AscentResult:
    """Complete analytic-ascent result; unresolved paths retain label -1."""

    labels: np.ndarray
    status: np.ndarray
    final_positions: np.ndarray
    terminal_values: np.ndarray
    steps_taken: np.ndarray
    supplied_attractors: np.ndarray
    candidate_attractors: np.ndarray

    @property
    def resolved(self) -> np.ndarray:
        return self.status == int(AscentStatus.CAPTURED)

    @property
    def unresolved(self) -> np.ndarray:
        return ~self.resolved

    @property
    def status_counts(self) -> dict[str, int]:
        return {
            item.name.lower(): int(np.count_nonzero(self.status == int(item)))
            for item in AscentStatus
        }


@dataclass(slots=True, frozen=True)
class SurfaceMesh:
    """Oriented triangular surface used for an independent flux check."""

    vertices: np.ndarray
    triangles: np.ndarray


@dataclass(slots=True, frozen=True)
class SurfaceFluxReport:
    """Normalized RMS flux and its unnormalized surface integrals."""

    eta_rms: float
    numerator: float
    denominator: float
    area: float
    sample_count: int


@dataclass(slots=True, frozen=True)
class AxisymmetricSurface:
    """Meridional representation of a diatomic zero-flux separatrix."""

    critical_point: np.ndarray
    axis: np.ndarray
    radial_basis: np.ndarray
    radii: np.ndarray
    axial_offsets: np.ndarray
    integration_step: float


def _validated_values(grid: CubeGrid, values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise BasinError("basin values must be explicitly real")
    if array.size != grid.npts:
        raise BasinError(
            f"expected {grid.npts} basin values, received {array.size}"
        )
    flat = np.asarray(array, dtype=float).reshape(-1)
    if not np.all(np.isfinite(flat)):
        raise NonFiniteFieldError("basin field contains NaN or infinity")
    return flat


def _ongrid_pointer(grid: CubeGrid, v: np.ndarray) -> np.ndarray:
    """Flat index of each point's steepest-ascent neighbor (or self)."""
    nx, ny, nz = grid.shape
    pad = np.full((nx + 2, ny + 2, nz + 2), -np.inf)
    pad[1:-1, 1:-1, 1:-1] = v

    best_gain = np.zeros((nx, ny, nz))
    flat_idx = np.arange(v.size).reshape(nx, ny, nz)
    pointer = flat_idx.copy()

    strides = np.array([ny * nz, nz, 1])
    for dx, dy, dz in product((-1, 0, 1), repeat=3):
        if dx == dy == dz == 0:
            continue
        dist = float(np.linalg.norm(np.array([dx, dy, dz]) * grid.step))
        nb = pad[
            1 + dx : nx + 1 + dx, 1 + dy : ny + 1 + dy, 1 + dz : nz + 1 + dz
        ]
        gain = (nb - v) / dist
        better = gain > best_gain
        shift = int(np.dot([dx, dy, dz], strides))
        pointer[better] = flat_idx[better] + shift
        best_gain = np.maximum(best_gain, gain)
    return pointer.ravel()


def _plateau_roots(
    grid: CubeGrid,
    values: np.ndarray,
    roots: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> np.ndarray:
    """Roots having an equal-valued 26-neighbor are non-isolated plateaus."""
    nx, ny, nz = grid.shape
    shaped = values.reshape(grid.shape)
    plateau = []
    for root in roots:
        i, j, k = np.unravel_index(int(root), grid.shape)
        value = shaped[i, j, k]
        is_plateau = False
        for di, dj, dk in product((-1, 0, 1), repeat=3):
            if di == dj == dk == 0:
                continue
            ii, jj, kk = i + di, j + dj, k + dk
            if not (0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz):
                continue
            if np.isclose(shaped[ii, jj, kk], value, atol=atol, rtol=rtol):
                is_plateau = True
                break
        if is_plateau:
            plateau.append(int(root))
    return np.asarray(plateau, dtype=np.int64)


def _resolve_pointer(pointer: np.ndarray) -> np.ndarray:
    resolved = pointer.copy()
    for _ in range(max(1, int(np.ceil(np.log2(max(2, pointer.size)))) + 2)):
        following = resolved[resolved]
        if np.array_equal(following, resolved):
            return resolved
        resolved = following
    raise BasinError("strict-ascent pointers did not reach terminal points")


def assign_basins(
    grid: CubeGrid,
    values: np.ndarray,
    *,
    plateau_policy: Literal["raise", "unresolved"] = "raise",
    plateau_atol: float = 0.0,
    plateau_rtol: float = 0.0,
) -> BasinResult:
    """Assign every grid point to a basin of the scalar field.

    Parameters
    ----------
    grid : CubeGrid
        The grid geometry.
    values : np.ndarray
        Field values, shape (npts,), C order.

    Returns
    -------
    BasinResult
        Labels (0..nbasins-1) and maxima positions.
    """
    if plateau_policy not in {"raise", "unresolved"}:
        raise BasinError("plateau_policy must be 'raise' or 'unresolved'")
    if not np.isfinite(plateau_atol) or plateau_atol < 0.0:
        raise BasinError("plateau_atol must be finite and nonnegative")
    if not np.isfinite(plateau_rtol) or plateau_rtol < 0.0:
        raise BasinError("plateau_rtol must be finite and nonnegative")

    flat = _validated_values(grid, values)
    shaped = flat.reshape(grid.shape)
    pointer = _ongrid_pointer(grid, shaped)
    endpoints = _resolve_pointer(pointer)
    roots = np.flatnonzero(pointer == np.arange(pointer.size))
    plateau = _plateau_roots(
        grid,
        flat,
        roots,
        atol=plateau_atol,
        rtol=plateau_rtol,
    )
    if plateau.size and plateau_policy == "raise":
        raise PlateauError(plateau)

    maxima = np.setdiff1d(roots, plateau, assume_unique=True)
    labels = np.full(flat.size, -1, dtype=np.int64)
    for basin_index, maximum in enumerate(maxima):
        labels[endpoints == maximum] = basin_index
    points = grid.points()
    return BasinResult(
        labels=labels,
        maxima=maxima,
        attractor_positions=points[maxima],
        attractor_values=flat[maxima],
        plateau_roots=plateau,
    )


def _boundary_mask(label3d: np.ndarray) -> np.ndarray:
    """Points with a face neighbor carrying a different label."""
    b = np.zeros(label3d.shape, dtype=bool)
    for axis in range(3):
        d = np.diff(label3d, axis=axis) != 0
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        b[tuple(lo)] |= d
        b[tuple(hi)] |= d
    return b


def assign_basins_neargrid(
    grid: CubeGrid,
    values: np.ndarray,
    max_rounds: int = 4,
    *,
    plateau_policy: Literal["raise", "unresolved"] = "raise",
) -> BasinResult:
    """Near-grid basin assignment (Tang-Sanville-Henkelman 2009).

    Runs the on-grid pass, then re-walks every basin-boundary point
    along the central-difference gradient with an accumulated
    fractional-step correction; the refinement repeats until the
    boundary set stops changing (or ``max_rounds``).

    Parameters
    ----------
    grid : CubeGrid
        The grid geometry.
    values : np.ndarray
        Field values, shape (npts,), C order.
    max_rounds : int
        Maximum boundary-refinement sweeps.

    Returns
    -------
    BasinResult
        Labels (0..nbasins-1, indexing the on-grid maxima) and maxima.
    """
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int):
        raise BasinError("max_rounds must be a positive integer")
    if max_rounds <= 0:
        raise BasinError("max_rounds must be a positive integer")
    flat_values = _validated_values(grid, values)
    base = assign_basins(grid, flat_values, plateau_policy=plateau_policy)
    nx, ny, nz = grid.shape
    v = flat_values.reshape(nx, ny, nz)
    label3d = base.labels.reshape(nx, ny, nz).copy()
    is_max = np.zeros(v.size, dtype=bool)
    is_max[base.maxima] = True

    vp = np.pad(v, 1, mode="edge")
    h = grid.step
    shape_arr = np.array([nx, ny, nz])
    max_steps = 2 * int(shape_arr.sum())
    pointer = _ongrid_pointer(grid, v)

    def gradient(pos: np.ndarray) -> np.ndarray:
        i, j, k = pos[:, 0] + 1, pos[:, 1] + 1, pos[:, 2] + 1
        g = np.empty((pos.shape[0], 3))
        g[:, 0] = (vp[i + 1, j, k] - vp[i - 1, j, k]) / (2 * h[0])
        g[:, 1] = (vp[i, j + 1, k] - vp[i, j - 1, k]) / (2 * h[1])
        g[:, 2] = (vp[i, j, k + 1] - vp[i, j, k - 1]) / (2 * h[2])
        return g

    def flat(pos: np.ndarray) -> np.ndarray:
        return (pos[:, 0] * ny + pos[:, 1]) * nz + pos[:, 2]

    labels_flat = label3d.ravel()
    for _ in range(max_rounds):
        walkers = np.argwhere(_boundary_mask(label3d) & (label3d >= 0))
        if walkers.shape[0] == 0:
            break
        pos = walkers.copy()
        delta = np.zeros((walkers.shape[0], 3))
        result = np.full(walkers.shape[0], -1, dtype=np.int64)
        active = np.ones(walkers.shape[0], dtype=bool)

        for _ in range(max_steps):
            idx = np.nonzero(active)[0]
            if idx.size == 0:
                break
            p = pos[idx]
            fp = flat(p)
            done = is_max[fp]
            if done.any():
                result[idx[done]] = labels_flat[fp[done]]
                active[idx[done]] = False
                idx = idx[~done]
                if idx.size == 0:
                    break
                p = pos[idx]
            g = gradient(p)
            scale = np.max(np.abs(g) / h, axis=1)
            stuck = scale <= 0.0
            if stuck.any():
                active[idx[stuck]] = False
                idx = idx[~stuck]
                if idx.size == 0:
                    break
                p = pos[idx]
                g = g[~stuck]
                scale = scale[~stuck]
            r = g / (scale[:, None] * h[None, :])
            s = np.rint(r + delta[idx]).astype(np.int64)
            np.clip(s, -1, 1, out=s)
            zero = ~s.any(axis=1)
            if zero.any():
                s[zero] = np.clip(np.rint(r[zero]), -1, 1).astype(np.int64)
            delta[idx] += r - s
            new_pos = np.clip(p + s, 0, shape_arr - 1)

            vf = v.ravel()
            downhill = vf[flat(new_pos)] <= vf[flat(p)]
            if downhill.any():
                og = pointer[flat(p[downhill])]
                new_pos[downhill] = np.stack(
                    np.unravel_index(og, (nx, ny, nz)), axis=1
                )
                delta[idx[downhill]] = 0.0

            frozen = (new_pos == p).all(axis=1)
            if frozen.any():
                active[idx[frozen]] = False
            pos[idx] = new_pos

        old = labels_flat[flat(walkers)]
        if np.array_equal(result, old):
            break
        labels_flat[flat(walkers)] = result
        label3d = labels_flat.reshape(nx, ny, nz)

    return BasinResult(
        labels=labels_flat,
        maxima=base.maxima,
        attractor_positions=base.attractor_positions,
        attractor_values=base.attractor_values,
        plateau_roots=base.plateau_roots,
    )


def assign_by_ascent(
    gradient_fn,
    points: np.ndarray,
    attractors: np.ndarray,
    step: float = 0.1,
    capture: float = 0.4,
    max_steps: int = 2000,
    *,
    gradient_tolerance: float = 1e-12,
    minimum_step: float | None = None,
    candidate_field_tolerance: float = 1e-10,
) -> AscentResult:
    """Grid-free assignment by analytic steepest-ascent tracing.

    Every point is walked along the normalized analytic gradient. The step is
    shortened continuously as a supplied attractor's capture sphere is
    approached. A path is never forcibly assigned: flat, nonfinite, stalled,
    and maximum-step trajectories retain label ``-1``.

    Parameters
    ----------
    gradient_fn : Callable
        Maps coords (n, 3) to (values (n,), gradients (n, 3)).
    points : np.ndarray
        Start points, shape (npts, 3).
    attractors : np.ndarray
        Attractor positions, shape (natt, 3); returned labels index
        this array.
    step : float
        Euler step length, Bohr.
    capture : float
        Capture radius around each attractor, Bohr.
    max_steps : int
        Step budget; stragglers are assigned to the nearest attractor.

    Returns
    -------
    AscentResult
        Labels, terminal classes, endpoints, and candidate nonnuclear
        attractors inferred from clustered flat/stalled endpoints.
    """
    starts = np.asarray(points, dtype=float)
    targets = np.asarray(attractors, dtype=float)
    if starts.ndim != 2 or starts.shape[1] != 3:
        raise BasinError("points must have shape (n, 3)")
    if targets.ndim != 2 or targets.shape[1] != 3 or targets.shape[0] == 0:
        raise BasinError("attractors must have nonempty shape (n, 3)")
    if not np.all(np.isfinite(starts)) or not np.all(np.isfinite(targets)):
        raise BasinError("points and attractors must be finite")
    for name, value in (
        ("step", step),
        ("capture", capture),
        ("gradient_tolerance", gradient_tolerance),
        ("candidate_field_tolerance", candidate_field_tolerance),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise BasinError(f"{name} must be finite and nonnegative")
    if step == 0.0 or capture == 0.0 or gradient_tolerance == 0.0:
        raise BasinError(
            "step, capture, and gradient_tolerance must be positive"
        )
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise BasinError("max_steps must be a positive integer")
    if max_steps <= 0:
        raise BasinError("max_steps must be a positive integer")
    min_step = step / 4096.0 if minimum_step is None else minimum_step
    if not np.isfinite(min_step) or min_step <= 0.0 or min_step > step:
        raise BasinError("minimum_step must be in (0, step]")

    pos = starts.copy()
    labels = np.full(starts.shape[0], -1, dtype=np.int64)
    status = np.full(starts.shape[0], -1, dtype=np.int8)
    steps_taken = np.zeros(starts.shape[0], dtype=np.int64)
    terminal_values = np.full(starts.shape[0], np.nan)
    active = np.ones(starts.shape[0], dtype=bool)

    for _ in range(max_steps):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        p = pos[idx]
        d = np.linalg.norm(p[:, None, :] - targets[None, :, :], axis=2)
        near = d.min(axis=1) <= capture
        if near.any():
            labels[idx[near]] = d[near].argmin(axis=1)
            status[idx[near]] = int(AscentStatus.CAPTURED)
            active[idx[near]] = False
            idx = idx[~near]
            if idx.size == 0:
                break
            p = pos[idx]
        values, g = gradient_fn(p)
        values = np.asarray(values)
        g = np.asarray(g)
        if values.shape != (p.shape[0],) or g.shape != p.shape:
            raise BasinError("gradient_fn must return shapes (n,) and (n, 3)")
        finite = np.isfinite(values) & np.all(np.isfinite(g), axis=1)
        if (~finite).any():
            status[idx[~finite]] = int(AscentStatus.NONFINITE)
            terminal_values[idx[~finite]] = values[~finite]
            active[idx[~finite]] = False
            idx = idx[finite]
            if idx.size == 0:
                continue
            p = p[finite]
            values = values[finite]
            g = g[finite]
        norms = np.linalg.norm(g, axis=1)
        flat_g = norms <= gradient_tolerance
        if flat_g.any():
            status[idx[flat_g]] = int(AscentStatus.FLAT)
            terminal_values[idx[flat_g]] = values[flat_g]
            active[idx[flat_g]] = False
            idx = idx[~flat_g]
            if idx.size == 0:
                break
            p = pos[idx]
            g = g[~flat_g]
            norms = norms[~flat_g]
            values = values[~flat_g]
        directions = g / norms[:, None]
        target_distance = np.linalg.norm(
            p[:, None, :] - targets[None, :, :], axis=2
        ).min(axis=1)
        adaptive_step = np.clip(
            0.5 * (target_distance - capture), min_step, step
        )
        trial_pos = p + adaptive_step[:, None] * directions
        stalled = np.all(trial_pos == p, axis=1)
        if stalled.any():
            status[idx[stalled]] = int(AscentStatus.STALLED)
            terminal_values[idx[stalled]] = values[stalled]
            active[idx[stalled]] = False
        moving = ~stalled
        if moving.any():
            moving_global = idx[moving]
            pos[moving_global] = trial_pos[moving]
            steps_taken[moving_global] += 1

    rem = np.nonzero(active)[0]
    if rem.size:
        status[rem] = int(AscentStatus.MAX_STEPS)
    candidates = _cluster_candidates(
        pos[
            (status == int(AscentStatus.FLAT))
            | (status == int(AscentStatus.STALLED))
        ],
        terminal_values[
            (status == int(AscentStatus.FLAT))
            | (status == int(AscentStatus.STALLED))
        ],
        targets,
        capture,
        candidate_field_tolerance,
    )
    return AscentResult(
        labels=labels,
        status=status,
        final_positions=pos,
        terminal_values=terminal_values,
        steps_taken=steps_taken,
        supplied_attractors=targets.copy(),
        candidate_attractors=candidates,
    )


def _cluster_candidates(
    endpoints: np.ndarray,
    values: np.ndarray,
    supplied: np.ndarray,
    capture: float,
    field_tolerance: float,
) -> np.ndarray:
    """Greedily cluster unresolved stationary endpoints away from known CPs."""
    if endpoints.size == 0:
        return np.empty((0, 3))
    keep = np.all(np.isfinite(endpoints), axis=1) & np.isfinite(values)
    finite = endpoints[keep]
    finite_values = values[keep]
    if finite.size == 0:
        return np.empty((0, 3))
    significant = np.abs(finite_values) > field_tolerance
    finite = finite[significant]
    if finite.size == 0:
        return np.empty((0, 3))
    away = (
        np.linalg.norm(finite[:, None, :] - supplied[None, :, :], axis=2).min(
            axis=1
        )
        > capture
    )
    remaining = finite[away]
    centers: list[np.ndarray] = []
    while remaining.shape[0]:
        seed = remaining[0]
        member = np.linalg.norm(remaining - seed, axis=1) <= 0.5 * capture
        centers.append(remaining[member].mean(axis=0))
        remaining = remaining[~member]
    if not centers:
        return np.empty((0, 3))
    return np.stack(centers)


def partition_surface_mesh(
    grid: CubeGrid,
    result: BasinResult,
    *,
    basin_pair: tuple[int, int] | None = None,
) -> SurfaceMesh:
    """Triangulate voxel faces separating resolved basins.

    This is a faithful surface of the discrete final partition. It is useful
    as a diagnostic; a converged smooth surface may be required to meet the
    contract's stringent flux threshold.
    """
    labels = np.asarray(result.labels)
    if labels.shape != (grid.npts,):
        raise BasinError("basin labels do not match the grid")
    shaped = labels.reshape(grid.shape)
    pair = None if basin_pair is None else tuple(sorted(basin_pair))
    vertices: list[np.ndarray] = []
    triangles: list[tuple[int, int, int]] = []
    origin = np.asarray(grid.origin)
    step_vector = np.asarray(grid.step)
    for axis in range(3):
        other = [item for item in range(3) if item != axis]
        for index in np.ndindex(grid.shape):
            if index[axis] >= grid.shape[axis] - 1:
                continue
            neighbor = list(index)
            neighbor[axis] += 1
            left = int(shaped[index])
            right = int(shaped[tuple(neighbor)])
            if left < 0 or right < 0 or left == right:
                continue
            if pair is not None and tuple(sorted((left, right))) != pair:
                continue
            center = origin + np.asarray(index, dtype=float) * step_vector
            center[axis] += 0.5 * step_vector[axis]
            corners = []
            for s0, s1 in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                point = center.copy()
                point[other[0]] += s0 * step_vector[other[0]]
                point[other[1]] += s1 * step_vector[other[1]]
                corners.append(point)
            base = len(vertices)
            vertices.extend(corners)
            triangles.extend(
                ((base, base + 1, base + 2), (base, base + 2, base + 3))
            )
    if not triangles:
        raise DegenerateSurfaceError(
            "partition has no resolved inter-basin surface"
        )
    return SurfaceMesh(
        vertices=np.asarray(vertices),
        triangles=np.asarray(triangles, dtype=np.int64),
    )


def surface_flux(
    mesh: SurfaceMesh,
    gradient_fn,
    *,
    denominator_tolerance: float = 1e-300,
) -> SurfaceFluxReport:
    """Evaluate normalized RMS analytic-gradient flux on a triangle mesh."""
    vertices = np.asarray(mesh.vertices, dtype=float)
    triangles = np.asarray(mesh.triangles)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise BasinError("surface vertices must have shape (n, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise BasinError("surface triangles must have shape (m, 3)")
    if not np.all(np.isfinite(vertices)):
        raise BasinError("surface vertices must be finite")
    if np.any(triangles < 0) or np.any(triangles >= vertices.shape[0]):
        raise BasinError("surface triangle index is out of range")
    tri = vertices[triangles]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    if np.any(twice_area <= 0.0):
        raise DegenerateSurfaceError("surface contains a zero-area triangle")
    normals = cross / twice_area[:, None]
    areas = 0.5 * twice_area
    centers = tri.mean(axis=1)
    _, gradients = gradient_fn(centers)
    gradients = np.asarray(gradients)
    if gradients.shape != centers.shape or not np.all(np.isfinite(gradients)):
        raise BasinError("gradient_fn returned invalid surface gradients")
    normal_flux = np.einsum("gi,gi->g", normals, gradients)
    numerator = float(np.dot(areas, normal_flux**2))
    denominator = float(
        np.dot(areas, np.einsum("gi,gi->g", gradients, gradients))
    )
    if not np.isfinite(denominator) or denominator <= denominator_tolerance:
        raise DegenerateSurfaceError(
            "surface-flux denominator is zero or numerically vacuous"
        )
    return SurfaceFluxReport(
        eta_rms=float(np.sqrt(numerator / denominator)),
        numerator=numerator,
        denominator=denominator,
        area=float(areas.sum()),
        sample_count=int(centers.shape[0]),
    )


def trace_axisymmetric_surface(
    gradient_fn,
    critical_point: np.ndarray,
    axis: np.ndarray,
    *,
    radial_extent: float,
    radial_step: float = 0.005,
    radial_basis: np.ndarray | None = None,
    denominator_tolerance: float = 1e-18,
) -> AxisymmetricSurface:
    """Integrate the diatomic zero-flux surface ``dz/dr = g_z/g_r``.

    The bond critical point seeds the separatrix. The first off-axis point
    uses the symmetry condition ``dz/dr=0`` at the axis; subsequent points
    use fourth-order Runge--Kutta integration of analytic gradients.
    """
    center = np.asarray(critical_point, dtype=float)
    direction = np.asarray(axis, dtype=float)
    if center.shape != (3,) or direction.shape != (3,):
        raise BasinError("critical_point and axis must have shape (3,)")
    axis_norm = float(np.linalg.norm(direction))
    if not np.isfinite(axis_norm) or axis_norm <= 0.0:
        raise BasinError("axis must be finite and nonzero")
    direction /= axis_norm
    if radial_basis is None:
        candidate = np.array([1.0, 0.0, 0.0])
        if abs(float(candidate @ direction)) > 0.8:
            candidate = np.array([0.0, 1.0, 0.0])
        radial = candidate - (candidate @ direction) * direction
    else:
        radial = np.asarray(radial_basis, dtype=float)
        if radial.shape != (3,):
            raise BasinError("radial_basis must have shape (3,)")
        radial = radial - (radial @ direction) * direction
    radial_norm = float(np.linalg.norm(radial))
    if not np.isfinite(radial_norm) or radial_norm <= 0.0:
        raise BasinError("radial_basis must not be parallel to axis")
    radial /= radial_norm
    if not np.isfinite(radial_extent) or radial_extent <= 0.0:
        raise BasinError("radial_extent must be finite and positive")
    if not np.isfinite(radial_step) or radial_step <= 0.0:
        raise BasinError("radial_step must be finite and positive")
    intervals = int(np.ceil(radial_extent / radial_step))
    radii = np.linspace(0.0, radial_extent, intervals + 1)
    step_size = float(radii[1] - radii[0])
    offsets = np.zeros_like(radii)

    def slope(radius: float, offset: float) -> float:
        point = center + radius * radial + offset * direction
        _, gradient = gradient_fn(point[None, :])
        vector = np.asarray(gradient, dtype=float)[0]
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise BasinError(
                "gradient_fn returned an invalid surface gradient"
            )
        radial_gradient = float(vector @ radial)
        axial_gradient = float(vector @ direction)
        scale = max(float(np.linalg.norm(vector)), np.finfo(float).tiny)
        if abs(radial_gradient) <= denominator_tolerance * scale:
            raise DegenerateSurfaceError(
                "radial gradient is zero while tracing the separatrix"
            )
        return axial_gradient / radial_gradient

    if radii.size > 1:
        offsets[1] = 0.0
    for index in range(1, radii.size - 1):
        radius = radii[index]
        offset = offsets[index]
        h = radii[index + 1] - radius
        k1 = slope(radius, offset)
        k2 = slope(radius + 0.5 * h, offset + 0.5 * h * k1)
        k3 = slope(radius + 0.5 * h, offset + 0.5 * h * k2)
        k4 = slope(radius + h, offset + h * k3)
        offsets[index + 1] = offset + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return AxisymmetricSurface(
        critical_point=center,
        axis=direction,
        radial_basis=radial,
        radii=radii,
        axial_offsets=offsets,
        integration_step=step_size,
    )


def axisymmetric_surface_mesh(
    surface: AxisymmetricSurface,
    *,
    angular_points: int = 128,
) -> SurfaceMesh:
    """Triangulate an axisymmetric meridian for archival/visual inspection."""
    if (
        isinstance(angular_points, bool)
        or not isinstance(angular_points, int)
        or angular_points < 8
    ):
        raise BasinError("angular_points must be an integer >= 8")
    second_radial = np.cross(surface.axis, surface.radial_basis)
    angles = np.arange(angular_points) * (2.0 * np.pi / angular_points)
    vertices = [surface.critical_point.copy()]
    for radius, offset in zip(
        surface.radii[1:], surface.axial_offsets[1:], strict=True
    ):
        for angle in angles:
            radial = (
                np.cos(angle) * surface.radial_basis
                + np.sin(angle) * second_radial
            )
            vertices.append(
                surface.critical_point
                + offset * surface.axis
                + radius * radial
            )
    triangles: list[tuple[int, int, int]] = []
    first_ring = 1
    for angular in range(angular_points):
        triangles.append(
            (
                0,
                first_ring + angular,
                first_ring + (angular + 1) % angular_points,
            )
        )
    for ring in range(surface.radii.size - 2):
        lower = 1 + ring * angular_points
        upper = lower + angular_points
        for angular in range(angular_points):
            following = (angular + 1) % angular_points
            triangles.extend(
                (
                    (lower + angular, upper + angular, upper + following),
                    (lower + angular, upper + following, lower + following),
                )
            )
    return SurfaceMesh(
        vertices=np.asarray(vertices),
        triangles=np.asarray(triangles, dtype=np.int64),
    )


def axisymmetric_surface_flux(
    surface: AxisymmetricSurface,
    gradient_fn,
    *,
    angular_samples: int = 16,
    denominator_tolerance: float = 1e-300,
) -> SurfaceFluxReport:
    """Flux quadrature using finite meridian tangents and analytic gradients."""
    if (
        isinstance(angular_samples, bool)
        or not isinstance(angular_samples, int)
        or angular_samples < 4
    ):
        raise BasinError("angular_samples must be an integer >= 4")
    radii = surface.radii
    offsets = surface.axial_offsets
    if radii.size < 3:
        raise DegenerateSurfaceError("axisymmetric surface has too few rings")
    slopes = np.gradient(offsets, radii, edge_order=2)
    second_radial = np.cross(surface.axis, surface.radial_basis)
    angles = (np.arange(angular_samples) + 0.5) * (
        2.0 * np.pi / angular_samples
    )
    points: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    area_weights: list[float] = []
    radial_weights = np.empty_like(radii)
    radial_weights[1:-1] = 0.5 * (radii[2:] - radii[:-2])
    radial_weights[0] = 0.5 * (radii[1] - radii[0])
    radial_weights[-1] = 0.5 * (radii[-1] - radii[-2])
    angular_weight = 2.0 * np.pi / angular_samples
    for radius, offset, slope_value, radial_weight in zip(
        radii[1:],
        offsets[1:],
        slopes[1:],
        radial_weights[1:],
        strict=True,
    ):
        surface_factor = float(np.sqrt(1.0 + slope_value**2))
        for angle in angles:
            radial = (
                np.cos(angle) * surface.radial_basis
                + np.sin(angle) * second_radial
            )
            normal = (surface.axis - slope_value * radial) / surface_factor
            points.append(
                surface.critical_point
                + offset * surface.axis
                + radius * radial
            )
            normals.append(normal)
            area_weights.append(
                radius * surface_factor * radial_weight * angular_weight
            )
    sample_points = np.asarray(points)
    _, gradients = gradient_fn(sample_points)
    gradients = np.asarray(gradients, dtype=float)
    if gradients.shape != sample_points.shape or not np.all(
        np.isfinite(gradients)
    ):
        raise BasinError("gradient_fn returned invalid surface gradients")
    normal_array = np.asarray(normals)
    weights = np.asarray(area_weights)
    fluxes = np.einsum("gi,gi->g", normal_array, gradients)
    numerator = float(np.dot(weights, fluxes**2))
    denominator = float(
        np.dot(weights, np.einsum("gi,gi->g", gradients, gradients))
    )
    if not np.isfinite(denominator) or denominator <= denominator_tolerance:
        raise DegenerateSurfaceError(
            "surface-flux denominator is zero or numerically vacuous"
        )
    return SurfaceFluxReport(
        eta_rms=float(np.sqrt(numerator / denominator)),
        numerator=numerator,
        denominator=denominator,
        area=float(weights.sum()),
        sample_count=int(sample_points.shape[0]),
    )
