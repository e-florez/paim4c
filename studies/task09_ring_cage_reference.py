"""TASK-09 independent reference topology for ring and cage critical points.

Every critical point (CP) of the physical Dirac density ``rho_dirac`` and of
the modified-Dirac basin field ``phi_md`` is located by a route written in
this script:

1. a dense gradient sign-change scan over the atom box plus 4 bohr, in which
   a cell is a candidate when every Cartesian gradient component takes both
   signs on its eight corners (a component below 1e-10 of the local
   gradient norm counts as zero, since on a lattice plane that coincides
   with a mirror plane its sign is roundoff); candidate cells are then
   bisected, keeping the sub-cells that pass the same test, down to 0.005
   bohr;
2. a batched, damped Newton iteration on the analytic gradient from every
   candidate-cell centre and every bisection leaf, with a central
   finite-difference Hessian of the analytic gradient;
3. a final characterisation with Hessians at two steps whose difference is
   reported as the Hessian error.

A point is accepted only inside the box, with a support density of at least
1e-6 and a final Newton step ``|H^-1 g|`` of at most 1e-6 bohr. ``phi_md``
uses ``rho_dirac`` as its support. The two fields are scanned and refined
separately; neither is seeded from the other.

The refinement code under review (``critical_points.refine_critical_point``,
``critical_points.search_critical_points`` and
``critical_points.grid_candidate_seeds``) is never called.
``critical_points.refine_axis_root`` is used only as a second route along
symmetry axes.

Geometries
----------
cyclopropane, D3h
    r_e(C-C) = 1.5030 A, r_e(C-H) = 1.0786 A and angle HCH = 114.97 deg:
    J. Gauss, D. Cremer and J. F. Stanton, J. Phys. Chem. A 104, 1319
    (2000), DOI 10.1021/jp993189d.
P4, Td
    r(P-P) = 2.1994 A from gas electron diffraction: B. M. Cossairt et al.,
    J. Am. Chem. Soc. 132, 8459 (2010), DOI 10.1021/ja102580d.
promolecules
    ``sum_i exp(-alpha |r - R_i|^2)`` on an equilateral triangle, a regular
    tetrahedron and a regular hexagon with edge 2.0 bohr.

Angstrom values are converted with PySCF's ``lib.param.BOHR``. Every
geometry is centred on its centroid, so point-group operations are linear.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyscf
import scipy
from pyscf import gto
from pyscf.lib import param

import paim4c
from paim4c import critical_points, cube, dhf, fields


FieldGradient = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

STUDIES_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = STUDIES_DIR / "results" / "task09_ring_cage_reference"
ANGSTROM = 1.0 / param.BOHR
MARGIN = 4.0
SPACINGS = (0.20, 0.14, 0.10, 0.07)
LEAF_SIZE = 0.005
MAX_LEAVES = 200_000
ZERO_RELATIVE = 1e-10
CHUNK = 200_000
ITERATION_STEP = 5e-4
HESSIAN_STEPS = (1e-3, 5e-4)
TRUST_RADIUS = 0.25
MAX_ITERATIONS = 100
MAX_HALVINGS = 40
STOP_STEP = 1e-12
SINGULAR_RATIO = 1e-14
SUPPORT_FLOOR = 1e-6
NEWTON_STEP_LIMIT = 1e-6
SIGN_FACTOR = 10.0
RELATIVE_SIGN_FLOOR = 1e-10
MERGE_RADIUS = 1e-5
SUSPECT_RADIUS = 0.05
SPACING_MATCH_RADIUS = 1e-5
FIELD_MATCH_RADIUS = 0.05
SYMMETRY_TOLERANCE = 1e-3
NUCLEAR_RADIUS = 0.1
AXIS_SAMPLES = 4000
AXIS_RETRY_GRADIENT_TOLERANCE = 1e-4
TYPE_NAMES = {
    -3: "attractor_(3,-3)",
    -1: "bond_(3,-1)",
    1: "ring_(3,+1)",
    3: "cage_(3,+3)",
}
COUNT_KEYS = {
    "attractor_(3,-3)": "n",
    "bond_(3,-1)": "b",
    "ring_(3,+1)": "r",
    "cage_(3,+3)": "c",
}
Z_AXIS = np.array([0.0, 0.0, 1.0])

logger = logging.getLogger("task09")


@dataclass(frozen=True, slots=True)
class System:
    """A reference system and the facts the study checks it against."""

    name: str
    kind: str
    symbols: tuple[str, ...]
    coords: np.ndarray
    group: str
    expected: tuple[int, int, int, int] | None
    source: str
    alpha: float | None = None
    basis: str | None = None
    axes: tuple[tuple[str, tuple[float, float, float]], ...] = ()


@dataclass(frozen=True, slots=True)
class Lattice:
    """Uniform axis-aligned scan lattice, centred on the box centre."""

    origin: np.ndarray
    spacing: float
    shape: tuple[int, int, int]

    @property
    def upper(self) -> np.ndarray:
        return self.origin + self.spacing * (np.asarray(self.shape) - 1)

    def points(self) -> np.ndarray:
        axes = [
            self.origin[k] + self.spacing * np.arange(self.shape[k])
            for k in range(3)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([item.ravel() for item in mesh], axis=1)


# Geometry and symmetry -----------------------------------------------------


def _cyclopropane() -> tuple[tuple[str, ...], np.ndarray]:
    r_cc = 1.5030 * ANGSTROM
    r_ch = 1.0786 * ANGSTROM
    half_angle = 0.5 * np.radians(114.97)
    ring_radius = r_cc / np.sqrt(3.0)
    symbols: list[str] = []
    coords: list[np.ndarray] = []
    for k in range(3):
        angle = 2.0 * np.pi * k / 3.0
        radial = np.array([np.cos(angle), np.sin(angle), 0.0])
        carbon = ring_radius * radial
        symbols.append("C")
        coords.append(carbon)
        for sign in (1.0, -1.0):
            bond = np.cos(half_angle) * radial + sign * np.sin(half_angle) * (
                Z_AXIS
            )
            symbols.append("H")
            coords.append(carbon + r_ch * bond)
    return tuple(symbols), np.array(coords)


def _tetrahedron(edge: float) -> np.ndarray:
    half = edge / (2.0 * np.sqrt(2.0))
    vertices = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    return half * np.array(vertices, dtype=float)


def _polygon(members: int, edge: float) -> np.ndarray:
    radius = edge / (2.0 * np.sin(np.pi / members))
    angles = 2.0 * np.pi * np.arange(members) / members
    return radius * np.column_stack(
        (np.cos(angles), np.sin(angles), np.zeros(members))
    )


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    cross = np.array(
        [
            [0.0, -unit[2], unit[1]],
            [unit[2], 0.0, -unit[0]],
            [-unit[1], unit[0], 0.0],
        ]
    )
    return (
        np.cos(angle) * np.eye(3)
        + np.sin(angle) * cross
        + (1.0 - np.cos(angle)) * np.outer(unit, unit)
    )


def _point_group(name: str) -> list[np.ndarray]:
    """Close the generators of a point group into its operation list."""
    c2_x = _rotation(np.array([1.0, 0.0, 0.0]), np.pi)
    sigma_h = np.diag([1.0, 1.0, -1.0])
    generators = {
        "D3h": [_rotation(Z_AXIS, 2.0 * np.pi / 3.0), c2_x, sigma_h],
        "D6h": [_rotation(Z_AXIS, np.pi / 3.0), c2_x, sigma_h],
        "Td": [
            np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.diag([-1.0, -1.0, 1.0]),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        ],
    }[name]
    order = {"D3h": 12, "D6h": 24, "Td": 24}[name]
    group = [np.eye(3)]
    grown = True
    while grown:
        grown = False
        for element in list(group):
            for generator in generators:
                product = element @ generator
                if not any(np.allclose(product, item) for item in group):
                    group.append(product)
                    grown = True
    if len(group) != order:
        raise RuntimeError(f"{name} closure has {len(group)} operations")
    return group


def _group_atom_mismatch(
    operations: Sequence[np.ndarray],
    symbols: Sequence[str],
    coords: np.ndarray,
) -> float:
    worst = 0.0
    labels = np.asarray(symbols)
    for operation in operations:
        moved = coords @ operation.T
        for symbol, point in zip(symbols, moved):
            same = coords[labels == symbol]
            distance = float(np.min(np.linalg.norm(same - point, axis=1)))
            worst = max(worst, distance)
    return worst


def _systems(basis: str) -> dict[str, System]:
    c3h6_symbols, c3h6_coords = _cyclopropane()
    p4_coords = _tetrahedron(2.1994 * ANGSTROM)
    c2_axes = tuple(
        (f"C2_through_C{3 * k}", tuple(c3h6_coords[3 * k])) for k in range(3)
    )
    p4_c3 = tuple((f"C3_through_P{k}", tuple(p4_coords[k])) for k in range(4))
    p4_c2 = (
        ("C2_x", (1.0, 0.0, 0.0)),
        ("C2_y", (0.0, 1.0, 0.0)),
        ("C2_z", (0.0, 0.0, 1.0)),
    )
    promolecule = "analytic promolecule, edge 2.0 bohr"
    return {
        "triangle": System(
            "triangle",
            "promolecule",
            ("X",) * 3,
            _polygon(3, 2.0),
            "D3h",
            (3, 3, 1, 0),
            f"{promolecule}, alpha d^2 = 8",
            alpha=2.0,
        ),
        "triangle_threshold": System(
            "triangle_threshold",
            "promolecule",
            ("X",) * 3,
            _polygon(3, 2.0),
            "D3h",
            None,
            f"{promolecule}, alpha d^2 = 3 (centroid threshold)",
            alpha=0.75,
        ),
        "tetrahedron": System(
            "tetrahedron",
            "promolecule",
            ("X",) * 4,
            _tetrahedron(2.0),
            "Td",
            (4, 6, 4, 1),
            f"{promolecule}, alpha d^2 = 8",
            alpha=2.0,
        ),
        "tetrahedron_threshold": System(
            "tetrahedron_threshold",
            "promolecule",
            ("X",) * 4,
            _tetrahedron(2.0),
            "Td",
            None,
            f"{promolecule}, alpha d^2 = 4 (centroid threshold)",
            alpha=1.0,
        ),
        "hexagon": System(
            "hexagon",
            "promolecule",
            ("X",) * 6,
            _polygon(6, 2.0),
            "D6h",
            (6, 6, 1, 0),
            f"{promolecule}, alpha d^2 = 8",
            alpha=2.0,
        ),
        "cyclopropane": System(
            "cyclopropane",
            "dhf",
            c3h6_symbols,
            c3h6_coords,
            "D3h",
            (9, 9, 1, 0),
            "r_e(C-C) 1.5030 A, r_e(C-H) 1.0786 A, HCH 114.97 deg; "
            "Gauss, Cremer and Stanton, J. Phys. Chem. A 104, 1319 (2000)",
            basis=basis,
            axes=(("C3", (0.0, 0.0, 1.0)),) + c2_axes,
        ),
        "p4": System(
            "p4",
            "dhf",
            ("P",) * 4,
            p4_coords,
            "Td",
            (4, 6, 4, 1),
            "r(P-P) 2.1994 A (GED); Cossairt et al., "
            "J. Am. Chem. Soc. 132, 8459 (2010)",
            basis=basis,
            axes=p4_c3 + p4_c2,
        ),
    }


# Fields -------------------------------------------------------------------


def _evaluate(
    field: FieldGradient, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.ascontiguousarray(points, dtype=float)
    if coords.shape[0] == 0:
        return np.empty(0), np.empty((0, 3))
    values = np.empty(coords.shape[0])
    gradients = np.empty_like(coords)
    for start in range(0, coords.shape[0], CHUNK):
        stop = min(start + CHUNK, coords.shape[0])
        block_values, block_gradients = field(coords[start:stop])
        values[start:stop] = block_values
        gradients[start:stop] = block_gradients
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(gradients)):
        raise FloatingPointError("field returned a non-finite value")
    return values, gradients


def _promolecule(centres: np.ndarray, alpha: float) -> FieldGradient:
    def field(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros(points.shape[0])
        gradients = np.zeros_like(points)
        for centre in centres:
            offset = points - centre
            weight = np.exp(-alpha * np.einsum("ij,ij->i", offset, offset))
            values += weight
            gradients -= 2.0 * alpha * weight[:, None] * offset
        return values, gradients

    return field


def _promolecule_hessian(
    centres: np.ndarray, alpha: float, points: np.ndarray
) -> np.ndarray:
    hessian = np.zeros((points.shape[0], 3, 3))
    for centre in centres:
        offset = points - centre
        weight = np.exp(-alpha * np.einsum("ij,ij->i", offset, offset))
        outer = np.einsum("ai,aj->aij", offset, offset)
        hessian += weight[:, None, None] * (
            4.0 * alpha**2 * outer - 2.0 * alpha * np.eye(3)
        )
    return hessian


# Scan ---------------------------------------------------------------------


def _lattice(coords: np.ndarray, spacing: float) -> Lattice:
    lower = coords.min(axis=0) - MARGIN
    upper = coords.max(axis=0) + MARGIN
    counts = np.ceil((upper - lower) / spacing).astype(int) + 1
    centre = 0.5 * (lower + upper)
    origin = centre - 0.5 * spacing * (counts - 1)
    shape = (int(counts[0]), int(counts[1]), int(counts[2]))
    return Lattice(origin=origin, spacing=float(spacing), shape=shape)


def _candidate_cells(gradients: np.ndarray) -> np.ndarray:
    """Cells whose corners straddle zero in every gradient component.

    ``gradients`` has shape ``(..., nx, ny, nz, 3)``; the result has shape
    ``(..., nx - 1, ny - 1, nz - 1)``. A component below ``ZERO_RELATIVE``
    times the local gradient norm counts as zero: on a mirror plane that
    coincides with a lattice plane its sign is roundoff.
    """
    nx, ny, nz = gradients.shape[-4:-1]
    mask = np.ones((*gradients.shape[:-4], nx - 1, ny - 1, nz - 1), bool)
    norms = np.linalg.norm(gradients, axis=-1)
    for component in range(3):
        values = gradients[..., component]
        values = np.where(np.abs(values) <= ZERO_RELATIVE * norms, 0.0, values)
        corners = [
            values[..., i : nx - 1 + i, j : ny - 1 + j, k : nz - 1 + k]
            for i, j, k in itertools.product((0, 1), repeat=3)
        ]
        low = np.minimum.reduce(corners)
        high = np.maximum.reduce(corners)
        mask &= (low <= 0.0) & (high >= 0.0)
    return mask


def _bisect_cells(
    field: FieldGradient, corners: np.ndarray, size: float
) -> tuple[np.ndarray, list[int]]:
    """Halve candidate cells while their sub-cells pass the same test.

    A sharp nuclear maximum is concave only within a few hundredths of a
    bohr, so Newton from a coarse cell centre can leave it. Bisection keeps
    the sign-change test and stops at ``LEAF_SIZE``. It returns the leaf
    centres and the number of cells kept at every level.
    """
    lattice = 0.5 * np.array(list(itertools.product((0, 1, 2), repeat=3)))
    kept = [int(corners.shape[0])]
    while size > LEAF_SIZE and corners.shape[0]:
        points = corners[:, None, :] + size * lattice[None, :, :]
        _, gradients = _evaluate(field, points.reshape(-1, 3))
        mask = _candidate_cells(gradients.reshape(-1, 3, 3, 3, 3))
        cell, i, j, k = np.nonzero(mask)
        size *= 0.5
        corners = corners[cell] + size * np.column_stack((i, j, k))
        kept.append(int(corners.shape[0]))
        if corners.shape[0] > MAX_LEAVES:
            raise RuntimeError(f"bisection kept {corners.shape[0]} cells")
    return corners + 0.5 * size, kept


def _boundary_inward(gradients: np.ndarray) -> dict[str, Any]:
    """Inward gradient flux on the six lattice faces.

    The outward normal of a lower face is ``-e_k`` and of an upper face
    ``+e_k``; a sample is inward when ``g . n < 0``.
    """
    faces = {
        "x_lower": (gradients[0, :, :, :], 0, -1.0),
        "x_upper": (gradients[-1, :, :, :], 0, 1.0),
        "y_lower": (gradients[:, 0, :, :], 1, -1.0),
        "y_upper": (gradients[:, -1, :, :], 1, 1.0),
        "z_lower": (gradients[:, :, 0, :], 2, -1.0),
        "z_upper": (gradients[:, :, -1, :], 2, 1.0),
    }
    per_face: dict[str, float] = {}
    inward_total = 0
    samples = 0
    worst_cosine = np.inf
    for name, (face, axis, sign) in faces.items():
        normal_component = sign * face[..., axis]
        inward = normal_component < 0.0
        per_face[name] = float(inward.mean())
        inward_total += int(inward.sum())
        samples += int(inward.size)
        norms = np.linalg.norm(face, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cosine = np.where(norms > 0.0, -normal_component / norms, 0.0)
        worst_cosine = min(worst_cosine, float(cosine.min()))
    fraction = inward_total / samples
    if inward_total == samples:
        target: int | None = 1
    elif inward_total == 0:
        target = -1
    else:
        target = None
    return {
        "inward_fraction": fraction,
        "samples": samples,
        "per_face": per_face,
        "min_inward_cosine": worst_cosine,
        "poincare_hopf_target": target,
    }


# Refinement ---------------------------------------------------------------


def _hessian(
    field: FieldGradient, points: np.ndarray, step: float
) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference Hessian of the analytic gradient.

    Returns the symmetrised Hessians, shape (m, 3, 3), and the largest
    antisymmetric residual per point.
    """
    count = points.shape[0]
    offsets = step * np.eye(3)
    stencil = np.concatenate(
        (points[:, None, :] + offsets, points[:, None, :] - offsets), axis=1
    )
    _, gradients = _evaluate(field, stencil.reshape(-1, 3))
    gradients = gradients.reshape(count, 6, 3)
    raw = (gradients[:, :3, :] - gradients[:, 3:, :]) / (2.0 * step)
    transposed = raw.transpose(0, 2, 1)
    asymmetry = 0.5 * np.max(np.abs(raw - transposed), axis=(1, 2))
    return 0.5 * (raw + transposed), asymmetry


def _newton_steps(
    hessian: np.ndarray, gradients: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eigenvalues, vectors = np.linalg.eigh(hessian)
    magnitude = np.abs(eigenvalues)
    scale = magnitude.max(axis=1)
    singular = magnitude.min(axis=1) <= SINGULAR_RATIO * scale
    safe = np.where(singular[:, None], 1.0, eigenvalues)
    projected = np.einsum("aji,aj->ai", vectors, gradients)
    steps = -np.einsum("aij,aj->ai", vectors, projected / safe)
    return steps, singular, eigenvalues


def _newton(
    field: FieldGradient,
    seeds: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched Newton iteration damped by a gradient-norm line search."""
    points = np.array(seeds, dtype=float)
    status = np.full(points.shape[0], "active", dtype=object)
    iterations = np.zeros(points.shape[0], dtype=int)
    for _ in range(MAX_ITERATIONS):
        active = np.flatnonzero(status == "active")
        if active.size == 0:
            break
        current = points[active]
        _, gradients = _evaluate(field, current)
        hessian, _ = _hessian(field, current, ITERATION_STEP)
        steps, singular, _ = _newton_steps(hessian, gradients)
        lengths = np.linalg.norm(steps, axis=1)
        done = ~singular & (lengths <= STOP_STEP)
        status[active[singular]] = "singular_hessian"
        status[active[done]] = "converged"
        moving = ~singular & ~done
        steps[moving] *= np.minimum(1.0, TRUST_RADIUS / lengths[moving])[
            :, None
        ]
        norms = np.linalg.norm(gradients, axis=1)
        alpha = np.ones(active.size)
        accepted = np.zeros(active.size, dtype=bool)
        for _ in range(MAX_HALVINGS):
            trial = np.flatnonzero(moving & ~accepted)
            if trial.size == 0:
                break
            candidate = current[trial] + alpha[trial, None] * steps[trial]
            _, trial_gradients = _evaluate(field, candidate)
            better = np.linalg.norm(trial_gradients, axis=1) < norms[trial]
            accepted[trial[better]] = True
            alpha[trial[~better]] *= 0.5
        iterations[active[moving]] += 1
        status[active[moving & ~accepted]] = "stalled"
        moved = active[accepted]
        points[moved] = current[accepted] + (
            alpha[accepted, None] * steps[accepted]
        )
        outside = np.any(
            (points[moved] < lower) | (points[moved] > upper), axis=1
        )
        status[moved[outside]] = "left_box"
    status[status == "active"] = "max_iterations"
    return points, status, iterations


def _classify(eigenvalues: np.ndarray, error: float) -> tuple[int, int, str]:
    largest = float(np.max(np.abs(eigenvalues)))
    threshold = max(SIGN_FACTOR * error, RELATIVE_SIGN_FLOOR * largest)
    significant = np.abs(eigenvalues) > threshold
    rank = int(significant.sum())
    signature = int(np.sign(eigenvalues[significant]).sum())
    if rank == 3:
        return rank, signature, TYPE_NAMES[signature]
    return rank, signature, f"degenerate_({rank},{signature:+d})"


def _characterise(
    field: FieldGradient,
    support: FieldGradient,
    points: np.ndarray,
    exact_hessian: Callable[[np.ndarray], np.ndarray] | None,
) -> dict[str, np.ndarray]:
    values, gradients = _evaluate(field, points)
    coarse, _ = _hessian(field, points, HESSIAN_STEPS[0])
    fine, asymmetry = _hessian(field, points, HESSIAN_STEPS[1])
    steps, singular, eigenvalues = _newton_steps(fine, gradients)
    newton = np.linalg.norm(steps, axis=1)
    newton[singular] = np.inf
    coarse_eigenvalues = np.linalg.eigvalsh(coarse)
    error = np.linalg.norm(coarse - fine, ord=2, axis=(1, 2))
    support_values, _ = _evaluate(support, points)
    result = {
        "values": values,
        "gradient_norms": np.linalg.norm(gradients, axis=1),
        "hessians": fine,
        "eigenvalues": eigenvalues,
        "coarse_eigenvalues": coarse_eigenvalues,
        "hessian_errors": error,
        "asymmetry": asymmetry,
        "newton_steps": newton,
        "support": support_values,
    }
    if exact_hessian is not None:
        exact = exact_hessian(points)
        result["exact_eigenvalues"] = np.linalg.eigvalsh(exact)
        result["exact_hessian_deviation"] = np.max(
            np.abs(fine - exact), axis=(1, 2)
        )
    return result


def _clusters(points: np.ndarray, priority: np.ndarray) -> list[np.ndarray]:
    remaining = np.argsort(priority, kind="stable")
    groups: list[np.ndarray] = []
    while remaining.size:
        head = points[remaining[0]]
        near = np.linalg.norm(points[remaining] - head, axis=1) <= (
            MERGE_RADIUS
        )
        groups.append(remaining[near])
        remaining = remaining[~near]
    return groups


def _label(
    classification: str,
    position: np.ndarray,
    symbols: Sequence[str],
    coords: np.ndarray,
) -> tuple[str, str]:
    distances = np.linalg.norm(coords - position, axis=1)
    order = np.argsort(distances, kind="stable")
    if classification == "attractor_(3,-3)":
        return "attractor", "attractor"
    if classification == "bond_(3,-1)":
        first, second = sorted(int(item) for item in order[:2])
        pair = f"{symbols[first]}{first}-{symbols[second]}{second}"
        bond = "-".join(sorted((symbols[first], symbols[second])))
        return f"bond {pair}", f"bond {bond}"
    if classification == "ring_(3,+1)":
        return "ring", "ring"
    if classification == "cage_(3,+3)":
        return "cage", "cage"
    return "degenerate", "degenerate"


def _records(
    system: System,
    data: dict[str, np.ndarray],
    points: np.ndarray,
    status: np.ndarray,
    iterations: np.ndarray,
    origins: np.ndarray,
    indices: np.ndarray,
) -> list[dict[str, Any]]:
    if indices.size == 0:
        return []
    groups = _clusters(points[indices], data["newton_steps"][indices])
    records = []
    for group in groups:
        members = indices[group]
        head = members[0]
        classes = set()
        for member in members:
            classes.add(
                _classify(
                    data["eigenvalues"][member], data["hessian_errors"][member]
                )[2]
            )
        rank, signature, classification = _classify(
            data["eigenvalues"][head], data["hessian_errors"][head]
        )
        label, kind = _label(
            classification, points[head], system.symbols, system.coords
        )
        eigenvalues = data["eigenvalues"][head]
        spread = float(
            np.max(np.linalg.norm(points[members] - points[head], axis=1))
        )
        statuses: dict[str, int] = {}
        for item in status[members]:
            statuses[str(item)] = statuses.get(str(item), 0) + 1
        record: dict[str, Any] = {
            "classification": classification,
            "rank": rank,
            "signature": signature,
            "index_sign_det_h": int(np.prod(np.sign(eigenvalues)))
            if rank == 3
            else None,
            "label": label,
            "kind": kind,
            "position": points[head],
            "value": data["values"][head],
            "gradient_norm": data["gradient_norms"][head],
            "newton_step": data["newton_steps"][head],
            "support": data["support"][head],
            "hessian": data["hessians"][head],
            "eigenvalues": eigenvalues,
            "eigenvalues_coarse_step": data["coarse_eigenvalues"][head],
            "eigenvalue_error": data["hessian_errors"][head],
            "eigenvalue_step_differences": np.abs(
                data["coarse_eigenvalues"][head] - eigenvalues
            ),
            "smallest_abs_eigenvalue": float(np.min(np.abs(eigenvalues))),
            "hessian_asymmetry": data["asymmetry"][head],
            "seeds_converged_here": int(members.size),
            "cell_centre_seeds_here": int(np.sum(origins[members] == "cell")),
            "leaf_seeds_here": int(np.sum(origins[members] == "leaf")),
            "seed_spread": spread,
            "seed_classifications": sorted(classes),
            "loop_status": statuses,
            "max_iterations_used": int(np.max(iterations[members])),
        }
        if "exact_eigenvalues" in data:
            record["exact_eigenvalues"] = data["exact_eigenvalues"][head]
            record["fd_minus_exact_hessian_max"] = data[
                "exact_hessian_deviation"
            ][head]
        records.append(record)
    _assign_attractors(records, system.symbols, system.coords)
    order = {name: rank for rank, name in enumerate(COUNT_KEYS)}
    records.sort(
        key=lambda item: (
            order.get(item["classification"], len(order)),
            item["label"],
            tuple(np.round(item["position"], 6)),
        )
    )
    return records


def _assign_attractors(
    records: Sequence[dict[str, Any]],
    symbols: Sequence[str],
    coords: np.ndarray,
) -> None:
    """Label the attractor nearest to each nucleus as that nucleus.

    Any other maximum is non-nuclear. ``nucleus_offset`` records how far the
    attractor lies from its nucleus, so no fixed radius decides the label.
    """
    attractors = [
        record
        for record in records
        if record["classification"] == "attractor_(3,-3)"
    ]
    for record in attractors:
        record["label"] = "non-nuclear attractor"
        record["kind"] = "non-nuclear attractor"
    if not attractors:
        return
    positions = np.array([record["position"] for record in attractors])
    for index, (symbol, nucleus) in enumerate(zip(symbols, coords)):
        distances = np.linalg.norm(positions - nucleus, axis=1)
        nearest = attractors[int(np.argmin(distances))]
        nearest["label"] = f"nucleus {symbol}{index}"
        nearest["kind"] = f"nucleus {symbol}"
        nearest["nucleus_offset"] = float(np.min(distances))


def _degenerate_clusters(
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    positions = [
        record["position"]
        for record in records
        if record["classification"] not in COUNT_KEYS
    ]
    clusters: list[list[np.ndarray]] = []
    for position in positions:
        for cluster in clusters:
            if any(
                np.linalg.norm(position - item) < SUSPECT_RADIUS
                for item in cluster
            ):
                cluster.append(position)
                break
        else:
            clusters.append([position])
    return [
        {
            "members": len(cluster),
            "centre": np.mean(cluster, axis=0),
            "radius": max(
                float(np.linalg.norm(item - np.mean(cluster, axis=0)))
                for item in cluster
            ),
        }
        for cluster in clusters
    ]


def _counts(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts = {"n": 0, "b": 0, "r": 0, "c": 0}
    degenerate = 0
    nuclear = 0
    for record in records:
        key = COUNT_KEYS.get(record["classification"])
        if key is None:
            degenerate += 1
            continue
        counts[key] += 1
        if record["kind"].startswith("nucleus"):
            nuclear += 1
    return {
        **counts,
        "degenerate": degenerate,
        "degenerate_clusters": len(_degenerate_clusters(records)),
        "nuclear_attractors": nuclear,
        "non_nuclear_attractors": counts["n"] - nuclear,
        "poincare_hopf": counts["n"] - counts["b"] + counts["r"] - counts["c"],
    }


def _bracketed_by_cells(
    lattice: Lattice,
    cells: np.ndarray,
    records: Sequence[dict[str, Any]],
) -> int:
    """Count critical points lying in a closed candidate cell of the scan."""
    candidates = {tuple(int(item) for item in cell) for cell in cells}
    count = 0
    for record in records:
        fraction = (record["position"] - lattice.origin) / lattice.spacing
        options = [
            {int(np.floor(value - 1e-9)), int(np.floor(value + 1e-9))}
            for value in fraction
        ]
        if any(index in candidates for index in itertools.product(*options)):
            count += 1
    return count


def _scan(
    system: System,
    field: FieldGradient,
    support: FieldGradient,
    spacing: float,
    exact_hessian: Callable[[np.ndarray], np.ndarray] | None,
) -> dict[str, Any]:
    lattice = _lattice(system.coords, spacing)
    start = time.perf_counter()
    _, gradients = _evaluate(field, lattice.points())
    evaluation_time = time.perf_counter() - start
    gradients = gradients.reshape((*lattice.shape, 3))
    cells = np.argwhere(_candidate_cells(gradients))
    boundary = _boundary_inward(gradients)
    del gradients
    corners = lattice.origin + cells * spacing
    start = time.perf_counter()
    leaves, bisection = _bisect_cells(field, corners, spacing)
    bisection_time = time.perf_counter() - start
    seeds = np.concatenate((corners + 0.5 * spacing, leaves))
    origin = np.array(
        ["cell"] * corners.shape[0] + ["leaf"] * leaves.shape[0], dtype=object
    )
    start = time.perf_counter()
    points, status, iterations = _newton(
        field, seeds, lattice.origin, lattice.upper
    )
    newton_time = time.perf_counter() - start
    start = time.perf_counter()
    inside = np.all(
        (points >= lattice.origin) & (points <= lattice.upper), axis=1
    )
    finite = inside & (status != "singular_hessian")
    data_rows = np.flatnonzero(finite)
    data = _characterise(field, support, points[data_rows], exact_hessian)
    full: dict[str, np.ndarray] = {}
    for key, array in data.items():
        filled = np.full(
            (points.shape[0], *array.shape[1:]), np.nan, dtype=float
        )
        filled[data_rows] = array
        full[key] = filled
    newton_ok = np.zeros(points.shape[0], dtype=bool)
    support_ok = np.zeros(points.shape[0], dtype=bool)
    newton_ok[data_rows] = data["newton_steps"] <= NEWTON_STEP_LIMIT
    support_ok[data_rows] = data["support"] >= SUPPORT_FLOOR
    accepted = finite & newton_ok & support_ok
    low_support = finite & newton_ok & ~support_ok
    characterise_time = time.perf_counter() - start
    status_counts: dict[str, int] = {}
    for item in status:
        status_counts[str(item)] = status_counts.get(str(item), 0) + 1
    records = _records(
        system,
        full,
        points,
        status,
        iterations,
        origin,
        np.flatnonzero(accepted),
    )
    rejected = _records(
        system,
        full,
        points,
        status,
        iterations,
        origin,
        np.flatnonzero(low_support),
    )
    from_cells_only = sum(
        1 for record in records if record["cell_centre_seeds_here"]
    )
    bracketed = _bracketed_by_cells(lattice, cells, records)
    return {
        "spacing": spacing,
        "lattice": {
            "origin": lattice.origin,
            "upper": lattice.upper,
            "shape": list(lattice.shape),
            "points": int(np.prod(lattice.shape)),
        },
        "candidate_cells": int(cells.shape[0]),
        "bisection_cells_per_level": bisection,
        "leaf_size": float(spacing / 2 ** (len(bisection) - 1)),
        "seeds": int(seeds.shape[0]),
        "critical_points_reached_from_cell_centres": from_cells_only,
        "critical_points_inside_candidate_cells": bracketed,
        "loop_status": status_counts,
        "seeds_outside_box_or_singular": int((~finite).sum()),
        "seeds_failing_newton_step": int((finite & ~newton_ok).sum()),
        "seeds_low_support": int(low_support.sum()),
        "seeds_accepted": int(accepted.sum()),
        "boundary": boundary,
        "critical_points": records,
        "rejected_low_support_points": rejected,
        "counts": _counts(records),
        "timings_s": {
            "grid_gradient": evaluation_time,
            "bisection": bisection_time,
            "newton": newton_time,
            "characterise": characterise_time,
        },
    }


def _same_set(
    first: Sequence[dict[str, Any]], second: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    unmatched = list(range(len(second)))
    matched = 0
    worst = 0.0
    for record in first:
        best = None
        for slot in unmatched:
            other = second[slot]
            if other["classification"] != record["classification"]:
                continue
            distance = float(
                np.linalg.norm(other["position"] - record["position"])
            )
            if distance <= SPACING_MATCH_RADIUS and (
                best is None or distance < best[1]
            ):
                best = (slot, distance)
        if best is not None:
            unmatched.remove(best[0])
            matched += 1
            worst = max(worst, best[1])
    return {
        "matched": matched,
        "only_in_this_scan": len(first) - matched,
        "only_in_finest_scan": len(unmatched),
        "max_matched_distance": worst,
        "identical": matched == len(first) == len(second),
    }


# Symmetry, separations and displacements ----------------------------------


def _site(
    operations: Sequence[np.ndarray], position: np.ndarray
) -> dict[str, Any]:
    stabiliser = [
        operation
        for operation in operations
        if np.linalg.norm(operation @ position - position)
        <= SYMMETRY_TOLERANCE
    ]
    projector = np.mean(stabiliser, axis=0)
    free = int(round(float(np.trace(projector))))
    residual = float(np.linalg.norm(position - projector @ position))
    stabiliser_motion = max(
        float(np.linalg.norm(operation @ position - position))
        for operation in stabiliser
    )
    axis = None
    plane = None
    eigenvalues, vectors = np.linalg.eigh(projector)
    if free == 1:
        axis = vectors[:, int(np.argmax(eigenvalues))]
        if float(axis @ position) < 0.0:
            axis = -axis
    if free == 2:
        # Basis of a mirror plane: the in-plane direction from the centroid
        # to the point, then its in-plane normal with a positive largest
        # component, so both components are reproducible.
        radial = projector @ position
        radial = radial / np.linalg.norm(radial)
        normal = vectors[:, int(np.argmin(eigenvalues))]
        across = np.cross(normal, radial)
        if across[int(np.argmax(np.abs(across)))] < 0.0:
            across = -across
        plane = np.stack((radial, across))
    return {
        "site_order": len(stabiliser),
        "orbit_size": len(operations) // len(stabiliser),
        "free_dimensions": free,
        "distance_from_symmetry_element": residual,
        "max_stabiliser_motion": stabiliser_motion,
        "free_axis": axis,
        "free_plane": plane,
        "projector": projector,
    }


def _symmetry(
    operations: Sequence[np.ndarray], records: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    worst_orbit = 0.0
    sites = []
    for record in records:
        position = record["position"]
        site = _site(operations, position)
        same = [
            other["position"]
            for other in records
            if other["classification"] == record["classification"]
        ]
        for operation in operations:
            image = operation @ position
            nearest = min(float(np.linalg.norm(image - item)) for item in same)
            worst_orbit = max(worst_orbit, nearest)
        entry = {
            "label": record["label"],
            "classification": record["classification"],
            "site_order": site["site_order"],
            "orbit_size": site["orbit_size"],
            "free_dimensions": site["free_dimensions"],
            "distance_from_symmetry_element": site[
                "distance_from_symmetry_element"
            ],
            "max_stabiliser_motion": site["max_stabiliser_motion"],
        }
        if site["free_dimensions"] == 0:
            entry["distance_from_centroid"] = float(np.linalg.norm(position))
        if site["free_dimensions"] == 1:
            entry["free_axis"] = site["free_axis"]
            entry["coordinate_along_free_axis"] = float(
                site["free_axis"] @ position
            )
        sites.append(entry)
    return {"orbit_closure_max_distance": worst_orbit, "sites": sites}


def _separations(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    bonds = [
        record
        for record in records
        if record["classification"] == "bond_(3,-1)"
    ]
    rows = []
    for record in records:
        if record["classification"] != "ring_(3,+1)" or not bonds:
            continue
        distances = sorted(
            (
                float(np.linalg.norm(bond["position"] - record["position"])),
                bond["label"],
            )
            for bond in bonds
        )
        rows.append(
            {
                "ring_position": record["position"],
                "nearest_bond": distances[0][1],
                "nearest_distance": distances[0][0],
                "all_distances": [
                    {"bond": label, "distance": value}
                    for value, label in distances
                ],
            }
        )
    return rows


def _displacements(
    operations: Sequence[np.ndarray],
    rho_records: Sequence[dict[str, Any]],
    phi_records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    used: set[int] = set()
    for record in rho_records:
        candidates = [
            (float(np.linalg.norm(other["position"] - record["position"])), j)
            for j, other in enumerate(phi_records)
            if other["classification"] == record["classification"]
        ]
        if not candidates:
            rows.append({"rho_label": record["label"], "matched": False})
            continue
        distance, slot = min(candidates)
        if distance > FIELD_MATCH_RADIUS or slot in used:
            rows.append({"rho_label": record["label"], "matched": False})
            continue
        used.add(slot)
        other = phi_records[slot]
        site = _site(operations, record["position"])
        delta = other["position"] - record["position"]
        free = site["projector"] @ delta
        row: dict[str, Any] = {
            "rho_label": record["label"],
            "phi_label": other["label"],
            "kind": record["kind"],
            "classification": record["classification"],
            "matched": True,
            "free_dimensions": site["free_dimensions"],
            "displacement_norm": distance,
            "free_component_norm": float(np.linalg.norm(free)),
            "pinned_component_norm": float(np.linalg.norm(delta - free)),
            "value_difference_phi_minus_rho": other["value"] - record["value"],
        }
        if site["free_dimensions"] == 1:
            row["free_axis"] = site["free_axis"]
            row["signed_free_displacement"] = float(site["free_axis"] @ delta)
        if site["free_dimensions"] == 2:
            row["free_plane_basis"] = site["free_plane"]
            row["free_plane_components"] = site["free_plane"] @ delta
        rows.append(row)
    return rows


def _displacement_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not row.get("matched"):
            continue
        entry = summary.setdefault(
            row["kind"],
            {
                "count": 0,
                "free_dimensions": row["free_dimensions"],
                "max_free_component": 0.0,
                "min_free_component": np.inf,
                "max_pinned_component": 0.0,
                "signed_free_displacements": [],
                "free_plane_components": [],
            },
        )
        entry["count"] += 1
        entry["max_free_component"] = max(
            entry["max_free_component"], row["free_component_norm"]
        )
        entry["min_free_component"] = min(
            entry["min_free_component"], row["free_component_norm"]
        )
        entry["max_pinned_component"] = max(
            entry["max_pinned_component"], row["pinned_component_norm"]
        )
        if "signed_free_displacement" in row:
            entry["signed_free_displacements"].append(
                row["signed_free_displacement"]
            )
        if "free_plane_components" in row:
            entry["free_plane_components"].append(row["free_plane_components"])
    return summary


# Axis route ---------------------------------------------------------------


def _axis_route(
    field: FieldGradient,
    system: System,
    lower: np.ndarray,
    upper: np.ndarray,
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for label, direction in system.axes:
        unit = np.asarray(direction, dtype=float)
        unit = unit / np.linalg.norm(unit)
        limits = []
        for k in range(3):
            if abs(unit[k]) > 1e-12:
                limits.append(sorted((lower[k] / unit[k], upper[k] / unit[k])))
        t_low = max(item[0] for item in limits)
        t_high = min(item[1] for item in limits)
        samples = np.linspace(t_low, t_high, AXIS_SAMPLES)
        _, gradients = _evaluate(field, samples[:, None] * unit)
        slope = gradients @ unit
        brackets = []
        for index in range(AXIS_SAMPLES - 1):
            if slope[index] == 0.0 and 0 < index:
                brackets.append((samples[index - 1], samples[index + 1]))
            elif slope[index] * slope[index + 1] < 0.0:
                brackets.append((samples[index], samples[index + 1]))
        for bracket in brackets:
            row: dict[str, Any] = {"axis": label, "bracket": bracket}
            try:
                axis_cp = critical_points.refine_axis_root(
                    field, np.zeros(3), unit.copy(), bracket
                )
                row["default_tolerance"] = True
            except critical_points.CriticalPointError as exc:
                row["default_tolerance"] = False
                row["default_error"] = str(exc)
                try:
                    axis_cp = critical_points.refine_axis_root(
                        field,
                        np.zeros(3),
                        unit.copy(),
                        bracket,
                        gradient_tolerance=AXIS_RETRY_GRADIENT_TOLERANCE,
                    )
                except critical_points.CriticalPointError as retry:
                    row["retry_error"] = str(retry)
                    rows.append(row)
                    continue
            row.update(
                {
                    "position": axis_cp.coordinates,
                    "value": axis_cp.value,
                    "gradient_norm": axis_cp.gradient_norm,
                    "classification": axis_cp.classification,
                    "eigenvalues": axis_cp.hessian_eigenvalues,
                    "uncertainty": axis_cp.uncertainty,
                }
            )
            nearest = min(
                records,
                key=lambda item: float(
                    np.linalg.norm(item["position"] - axis_cp.coordinates)
                ),
                default=None,
            )
            if nearest is not None:
                row["scan_match_label"] = nearest["label"]
                row["scan_match_classification"] = nearest["classification"]
                row["scan_match_distance"] = float(
                    np.linalg.norm(nearest["position"] - axis_cp.coordinates)
                )
                row["classification_agrees"] = (
                    nearest["classification"] == axis_cp.classification
                )
            rows.append(row)
    return rows


# Orchestration ------------------------------------------------------------


def _field_report(
    system: System,
    field: FieldGradient,
    support: FieldGradient,
    spacings: Sequence[float],
    operations: Sequence[np.ndarray],
    exact_hessian: Callable[[np.ndarray], np.ndarray] | None,
    field_name: str,
) -> dict[str, Any]:
    scans = []
    for spacing in spacings:
        start = time.perf_counter()
        scan = _scan(system, field, support, spacing, exact_hessian)
        scan["timings_s"]["total"] = time.perf_counter() - start
        counts = scan["counts"]
        logger.info(
            "%s %s h=%.3f: %d cells, %d accepted seeds -> "
            "n/b/r/c=%d/%d/%d/%d degenerate=%d PH=%d target=%s "
            "inward=%.6f (%.1f s)",
            system.name,
            field_name,
            spacing,
            scan["candidate_cells"],
            scan["seeds_accepted"],
            counts["n"],
            counts["b"],
            counts["r"],
            counts["c"],
            counts["degenerate"],
            counts["poincare_hopf"],
            scan["boundary"]["poincare_hopf_target"],
            scan["boundary"]["inward_fraction"],
            scan["timings_s"]["total"],
        )
        scans.append(scan)
    finest = scans[-1]
    convergence = []
    converged_from = None
    for scan in scans:
        comparison = _same_set(
            scan["critical_points"], finest["critical_points"]
        )
        comparison["spacing"] = scan["spacing"]
        convergence.append(comparison)
    for index in range(len(scans)):
        if all(item["identical"] for item in convergence[index:]):
            converged_from = scans[index]["spacing"]
            break
    records = finest["critical_points"]
    counts = finest["counts"]
    target = finest["boundary"]["poincare_hopf_target"]
    expected = system.expected
    observed = (counts["n"], counts["b"], counts["r"], counts["c"])
    lattice = finest["lattice"]
    report: dict[str, Any] = {
        "field": field_name,
        "critical_points": records,
        "counts": counts,
        "expected_counts": expected,
        "matches_expected": None
        if expected is None
        else observed == tuple(expected) and counts["degenerate"] == 0,
        "poincare_hopf": counts["poincare_hopf"],
        "poincare_hopf_target": target,
        "poincare_hopf_satisfied": None
        if target is None
        else counts["poincare_hopf"] == target,
        "degenerate_clusters": _degenerate_clusters(records),
        "implied_degenerate_contribution": None
        if target is None or not counts["degenerate"]
        else target - counts["poincare_hopf"],
        "boundary": finest["boundary"],
        "rejected_low_support_points": finest["rejected_low_support_points"],
        "suspect_pairs": _suspects(records),
        "rcp_bcp_separations": _separations(records),
        "symmetry": _symmetry(operations, records),
        "scan_convergence": {
            "spacings": list(spacings),
            "converged_from_spacing": converged_from,
            "comparison_with_finest": convergence,
        },
        "scans": scans,
        "box": {"lower": lattice["origin"], "upper": lattice["upper"]},
    }
    return report


def _suspects(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for first, second in itertools.combinations(records, 2):
        if first["classification"] != second["classification"]:
            continue
        distance = float(
            np.linalg.norm(first["position"] - second["position"])
        )
        if distance < SUSPECT_RADIUS:
            rows.append(
                {
                    "labels": [first["label"], second["label"]],
                    "classification": first["classification"],
                    "distance": distance,
                }
            )
    return rows


def _run_system(system: System, spacings: Sequence[float]) -> dict[str, Any]:
    operations = _point_group(system.group)
    result: dict[str, Any] = {
        "system": system.name,
        "kind": system.kind,
        "geometry": {
            "units": "bohr",
            "source": system.source,
            "symbols": list(system.symbols),
            "coordinates": system.coords,
            "centroid": system.coords.mean(axis=0),
        },
        "point_group": {
            "name": system.group,
            "order": len(operations),
            "max_atom_mismatch": _group_atom_mismatch(
                operations, system.symbols, system.coords
            ),
        },
        "expected_counts": system.expected,
    }
    if system.kind == "promolecule":
        if system.alpha is None:
            raise ValueError("promolecule needs alpha")
        alpha = system.alpha
        field = _promolecule(system.coords, alpha)
        edge = float(np.linalg.norm(system.coords[0] - system.coords[1]))

        def exact(points: np.ndarray) -> np.ndarray:
            return _promolecule_hessian(system.coords, alpha, points)

        centroid = system.coords.mean(axis=0)[None, :]
        _, centroid_gradient = field(centroid)
        result["promolecule"] = {
            "alpha": alpha,
            "edge": edge,
            "alpha_d2": alpha * edge**2,
            "centroid_gradient_norm": float(np.linalg.norm(centroid_gradient)),
            "centroid_exact_eigenvalues": np.linalg.eigvalsh(
                exact(centroid)[0]
            ),
        }

        result["fields"] = {
            "promolecule": _field_report(
                system,
                field,
                field,
                spacings,
                operations,
                exact,
                "promolecule",
            )
        }
        return result

    mol = gto.M(
        atom=[
            (symbol, tuple(float(x) for x in point))
            for symbol, point in zip(system.symbols, system.coords)
        ],
        basis=system.basis,
        unit="Bohr",
        verbose=0,
    )
    start = time.perf_counter()
    mf = dhf.run_dhf(mol)
    dhf_time = time.perf_counter() - start
    logger.info(
        "%s DHF/%s E=%.10f nao_2c=%d in %.1f s",
        system.name,
        system.basis,
        mf.e_tot,
        mol.nao_2c(),
        dhf_time,
    )
    result["dhf"] = {
        "basis": system.basis,
        "energy": float(mf.e_tot),
        "converged": bool(mf.converged),
        "nao_2c": int(mol.nao_2c()),
        "nelectron": int(mol.nelectron),
        "nuclear_model": "point (PySCF default)",
        "light_speed": float(param.LIGHT_SPEED),
        "conv_tol": float(mf.conv_tol),
        "time_s": dhf_time,
    }

    def rho(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return fields.rho_dirac_gradient(
            mf, points, small_basis_convention="physical"
        )

    def phi(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return fields.phi_md_gradient(mf, points)

    reports = {}
    for field_name, field, support in (
        ("rho_dirac", rho, rho),
        ("phi_md", phi, rho),
    ):
        start = time.perf_counter()
        report = _field_report(
            system, field, support, spacings, operations, None, field_name
        )
        report["scan_time_s"] = time.perf_counter() - start
        box = report["box"]
        start = time.perf_counter()
        report["axis_route"] = _axis_route(
            field,
            system,
            np.asarray(box["lower"]),
            np.asarray(box["upper"]),
            report["critical_points"],
        )
        report["axis_route_time_s"] = time.perf_counter() - start
        reports[field_name] = report
    result["fields"] = reports
    result["phi_rho_displacements"] = _displacements(
        operations,
        reports["rho_dirac"]["critical_points"],
        reports["phi_md"]["critical_points"],
    )
    result["phi_rho_displacement_summary"] = _displacement_summary(
        result["phi_rho_displacements"]
    )
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _git_revision() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=STUDIES_DIR,
            capture_output=True,
            check=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _metadata(spacings: Sequence[float]) -> dict[str, Any]:
    script = Path(__file__).resolve()
    return {
        "paim4c_file": paim4c.__file__,
        "paim4c_source_revision": cube._source_tree_revision(),
        "git_head": _git_revision(),
        "script": str(script),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyscf": pyscf.__version__,
        "settings": {
            "margin_bohr": MARGIN,
            "spacings_bohr": list(spacings),
            "leaf_size_bohr": LEAF_SIZE,
            "max_leaves": MAX_LEAVES,
            "zero_relative": ZERO_RELATIVE,
            "iteration_hessian_step": ITERATION_STEP,
            "hessian_steps": list(HESSIAN_STEPS),
            "trust_radius": TRUST_RADIUS,
            "max_iterations": MAX_ITERATIONS,
            "stop_step": STOP_STEP,
            "support_floor": SUPPORT_FLOOR,
            "newton_step_limit": NEWTON_STEP_LIMIT,
            "sign_factor": SIGN_FACTOR,
            "relative_sign_floor": RELATIVE_SIGN_FLOOR,
            "merge_radius": MERGE_RADIUS,
            "suspect_radius": SUSPECT_RADIUS,
            "spacing_match_radius": SPACING_MATCH_RADIUS,
            "symmetry_tolerance": SYMMETRY_TOLERANCE,
            "nuclear_radius": NUCLEAR_RADIUS,
            "axis_samples": AXIS_SAMPLES,
            "axis_retry_gradient_tolerance": AXIS_RETRY_GRADIENT_TOLERANCE,
        },
    }


def _summary_row(result: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "expected_counts": result["expected_counts"],
        "dhf_time_s": result.get("dhf", {}).get("time_s"),
        "fields": {},
    }
    for name, report in result["fields"].items():
        counts = report["counts"]
        row["fields"][name] = {
            "counts": [counts["n"], counts["b"], counts["r"], counts["c"]],
            "degenerate": counts["degenerate"],
            "non_nuclear_attractors": counts["non_nuclear_attractors"],
            "matches_expected": report["matches_expected"],
            "poincare_hopf": report["poincare_hopf"],
            "poincare_hopf_target": report["poincare_hopf_target"],
            "poincare_hopf_satisfied": report["poincare_hopf_satisfied"],
            "inward_fraction": report["boundary"]["inward_fraction"],
            "converged_from_spacing": report["scan_convergence"][
                "converged_from_spacing"
            ],
            "scan_time_s": report.get("scan_time_s"),
        }
    return row


def main() -> None:
    """Run the reference study and write one JSON file per system."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("systems", nargs="*", choices=tuple(_systems("x")))
    parser.add_argument("--basis", default="unc-sto-3g")
    parser.add_argument(
        "--spacings", nargs="+", type=float, default=list(SPACINGS)
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    spacings = sorted(args.spacings, reverse=True)
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output / f"run{suffix}.log", mode="w"),
        ],
    )
    metadata = _metadata(spacings)
    logger.info("paim4c imported from %s", metadata["paim4c_file"])
    systems = _systems(args.basis)
    selected = args.systems or list(systems)
    summary: dict[str, Any] = {"metadata": metadata, "systems": {}}
    for name in selected:
        start = time.perf_counter()
        result = _run_system(systems[name], spacings)
        result["time_s"] = time.perf_counter() - start
        result["metadata"] = metadata
        path = args.output / f"{name}{suffix}.json"
        path.write_text(
            json.dumps(_jsonable(result), indent=2, allow_nan=False) + "\n"
        )
        summary["systems"][name] = _summary_row(result)
        logger.info("%s done in %.1f s -> %s", name, result["time_s"], path)
    path = args.output / f"summary{suffix}.json"
    path.write_text(
        json.dumps(_jsonable(summary), indent=2, allow_nan=False) + "\n"
    )
    logger.info("wrote %s", path)


if __name__ == "__main__":
    main()
