"""Basin populations: integrate a density over basin labels.

Two integrators:
- ``basin_populations``: plain voxel sums on the cube grid. Simple but
  inaccurate for sharp core cusps (a Cl core can be off by electrons
  at 0.14 Bohr spacing).
- ``quadrature_populations``: molecular (Becke) quadrature with basin
  membership looked up from the cube labels; accurate cores, small
  surface-attribution error confined to low-density regions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from pyscf import dft

from paim4c.basins import AscentResult, AxisymmetricSurface, BasinResult
from paim4c.grid import CubeGrid


class PopulationError(ValueError):
    """Base class for invalid population integration results."""


class UnresolvedChargeError(PopulationError):
    """Electron-weighted unresolved trajectories exceed the E1 gate."""

    def __init__(self, report: PopulationReport, limit: float):
        self.report = report
        self.limit = float(limit)
        super().__init__(
            "unresolved electron weight "
            f"{report.unresolved_charge:.12e} exceeds {self.limit:.12e}"
        )


class InvalidPartitionError(PopulationError):
    """The label map lacks the information needed to validate geometry."""


class OutOfDomainChargeError(PopulationError):
    """Electron weight outside a population domain exceeds its gate."""

    def __init__(self, charge: float, limit: float):
        self.charge = float(charge)
        self.limit = float(limit)
        super().__init__(
            "out-of-domain electron weight "
            f"{self.charge:.12e} exceeds {self.limit:.12e}"
        )


class PopulationConvergenceError(PopulationError):
    """A population convergence sequence is malformed."""


@dataclass(slots=True, frozen=True)
class PopulationUncertainty:
    """Conservative per-atom uncertainty decomposition, in electrons.

    Infinite components explicitly mean *not estimated*.  Such a budget is
    carried by low-level one-shot APIs but can never pass the D6 gate.
    """

    u_domain: np.ndarray
    u_spacing: np.ndarray
    u_partition: np.ndarray

    def __post_init__(self) -> None:
        arrays = []
        for name in ("u_domain", "u_spacing", "u_partition"):
            value = np.asarray(getattr(self, name), dtype=float).copy()
            if value.ndim != 1 or np.any(np.isnan(value)) or np.any(value < 0):
                raise PopulationError(
                    f"{name} must be a nonnegative one-dimensional array"
                )
            value.setflags(write=False)
            object.__setattr__(self, name, value)
            arrays.append(value)
        if len({value.shape for value in arrays}) != 1:
            raise PopulationError("uncertainty components must have one shape")

    @classmethod
    def unestimated(cls, natm: int) -> PopulationUncertainty:
        """Return an explicit, non-passing budget for a one-shot result."""
        if isinstance(natm, bool) or not isinstance(natm, int) or natm <= 0:
            raise PopulationError("natm must be a positive integer")
        unknown = np.full(natm, np.inf)
        return cls(unknown, unknown, unknown)

    @property
    def total(self) -> np.ndarray:
        """Conservative component sum for every atom."""
        return self.u_domain + self.u_spacing + self.u_partition

    @property
    def estimated(self) -> bool:
        """Whether every component is finite."""
        return bool(np.all(np.isfinite(self.total)))

    def passes(self, nelectron: float) -> bool:
        """Test the contract D6 global budget limit."""
        return self.estimated and bool(
            np.all(self.total <= 1e-4 * float(nelectron))
        )


@dataclass(slots=True, frozen=True)
class RecoveryDiagnostics:
    """Symmetric E4 normalization evidence, distinct from partition quality."""

    expected_electrons: float
    absolute_error: float
    recovery_percent: float
    total_uncertainty: float
    error_limit: float
    uncertainty_limit: float
    passes_99_9: bool


@dataclass(slots=True, frozen=True)
class PopulationValidation:
    """D4-D6 convergence result and its budgeted finest report."""

    report: PopulationReport
    spacing_values: np.ndarray
    spacing_populations: np.ndarray
    spacing_drift: np.ndarray
    spacing_converged: bool
    domain_values: np.ndarray
    domain_populations: np.ndarray
    domain_totals: np.ndarray
    domain_drift: np.ndarray
    domain_total_drift: float
    domain_converged: bool
    out_of_domain_converged: bool
    partition_drift: np.ndarray
    budget_converged: bool
    recovery_converged: bool
    passes: bool


@dataclass(slots=True, frozen=True)
class AscentConvergenceReport:
    """Step/capture sensitivity emitted by every ascent population run."""

    requested_step: float
    requested_capture: float
    final_step: float
    final_capture: float
    step_population_delta: np.ndarray
    capture_population_delta: np.ndarray
    step_unresolved_delta: float
    capture_unresolved_delta: float
    coarse_status_counts: dict[str, int]
    step_status_counts: dict[str, int]
    final_status_counts: dict[str, int]


@dataclass(slots=True, frozen=True)
class AscentPartition:
    """Three-resolution analytic-ascent partition on one quadrature."""

    coordinates: np.ndarray
    quadrature_weights: np.ndarray
    atom_coords: np.ndarray
    attractors: np.ndarray
    settings: tuple[tuple[float, float], ...]
    traces: tuple[AscentResult, ...]
    level: int
    max_steps: int


@dataclass(slots=True, frozen=True)
class PopulationReport:
    """Per-atom electronic populations.

    Attributes
    ----------
    populations : np.ndarray
        Electrons per atom, shape (natm,).
    total : float
        Sum over atoms.
    recovery : float
        Symmetric recovery fraction ``1 - |total-nelectron|/nelectron``.
        The contract's percentage ``R`` is in ``recovery_diagnostics``.
    uncertainty : PopulationUncertainty
        Explicit D6 components.  One-shot APIs return a non-passing,
        infinite budget until a convergence study estimates all components.
    recovery_diagnostics : RecoveryDiagnostics
        E4 normalization evidence.  It never certifies partition geometry.
    unresolved_charge : float
        Conservative absolute electron weight on unresolved points.
    valid_partition : bool
        Whether required geometry/provenance diagnostics are present.
    """

    populations: np.ndarray
    total: float
    recovery: float
    uncertainty: PopulationUncertainty
    recovery_diagnostics: RecoveryDiagnostics
    unresolved_charge: float = 0.0
    unresolved_fraction: float = 0.0
    out_of_domain_charge: float = 0.0
    out_of_domain_fraction: float = 0.0
    valid_partition: bool = True
    invalid_reasons: tuple[str, ...] = ()
    basin_populations: np.ndarray | None = None
    basin_owners: np.ndarray | None = None
    nonnuclear_attractors: np.ndarray | None = None
    status_counts: dict[str, int] | None = None
    convergence: AscentConvergenceReport | None = None


def _basin_owners(
    grid: CubeGrid, basins: BasinResult, atom_coords: np.ndarray
) -> np.ndarray:
    """Atom index owning each basin (nearest atom to its maximum)."""
    if basins.attractor_positions is None:
        max_pos = grid.points()[basins.maxima]
    else:
        max_pos = np.asarray(basins.attractor_positions)
    dists = np.linalg.norm(
        max_pos[:, None, :] - atom_coords[None, :, :], axis=2
    )
    return dists.argmin(axis=1)


def _report(
    per_basin: np.ndarray,
    owner: np.ndarray,
    natm: int,
    nelectron: int,
    *,
    unresolved_charge: float = 0.0,
    out_of_domain_charge: float = 0.0,
    valid_partition: bool = True,
    invalid_reasons: tuple[str, ...] = (),
    nonnuclear_attractors: np.ndarray | None = None,
    status_counts: dict[str, int] | None = None,
    convergence: AscentConvergenceReport | None = None,
    uncertainty: PopulationUncertainty | None = None,
    total_uncertainty: float = np.inf,
) -> PopulationReport:
    populations = np.zeros(natm)
    np.add.at(populations, owner, per_basin)
    total = float(populations.sum())
    if not np.isfinite(nelectron) or nelectron <= 0:
        raise PopulationError("nelectron must be finite and positive")
    if uncertainty is None:
        uncertainty = PopulationUncertainty.unestimated(natm)
    if uncertainty.total.shape != populations.shape:
        raise PopulationError("uncertainty shape does not match populations")
    diagnostics = _recovery_diagnostics(
        total, nelectron, total_uncertainty=total_uncertainty
    )
    return PopulationReport(
        populations=populations,
        total=total,
        recovery=diagnostics.recovery_percent / 100.0,
        uncertainty=uncertainty,
        recovery_diagnostics=diagnostics,
        unresolved_charge=float(unresolved_charge),
        unresolved_fraction=float(unresolved_charge / nelectron),
        out_of_domain_charge=float(out_of_domain_charge),
        out_of_domain_fraction=float(out_of_domain_charge / nelectron),
        valid_partition=bool(valid_partition),
        invalid_reasons=invalid_reasons,
        basin_populations=np.asarray(per_basin),
        basin_owners=np.asarray(owner),
        nonnuclear_attractors=nonnuclear_attractors,
        status_counts=status_counts,
        convergence=convergence,
    )


def _recovery_diagnostics(
    total: float,
    nelectron: float,
    *,
    total_uncertainty: float,
) -> RecoveryDiagnostics:
    """Construct the exact symmetric E4 recovery diagnostic."""
    expected = float(nelectron)
    uncertainty = float(total_uncertainty)
    if not np.isfinite(total) or not np.isfinite(expected) or expected <= 0:
        raise PopulationError(
            "total and nelectron must be finite and positive"
        )
    if np.isnan(uncertainty) or uncertainty < 0:
        raise PopulationError("total_uncertainty must be nonnegative")
    error = abs(float(total) - expected)
    error_limit = 1e-3 * expected
    uncertainty_limit = 1e-4 * expected
    recovery_percent = 100.0 * (1.0 - error / expected)
    passes = bool(
        error + uncertainty <= error_limit and uncertainty <= uncertainty_limit
    )
    return RecoveryDiagnostics(
        expected_electrons=expected,
        absolute_error=error,
        recovery_percent=recovery_percent,
        total_uncertainty=uncertainty,
        error_limit=error_limit,
        uncertainty_limit=uncertainty_limit,
        passes_99_9=passes,
    )


def with_uncertainty(
    report: PopulationReport,
    uncertainty: PopulationUncertainty,
    *,
    total_uncertainty: float,
) -> PopulationReport:
    """Return ``report`` with an estimated budget and refreshed E4 evidence."""
    if uncertainty.total.shape != report.populations.shape:
        raise PopulationError("uncertainty shape does not match populations")
    diagnostics = _recovery_diagnostics(
        report.total,
        report.recovery_diagnostics.expected_electrons,
        total_uncertainty=total_uncertainty,
    )
    return replace(
        report,
        recovery=diagnostics.recovery_percent / 100.0,
        uncertainty=uncertainty,
        recovery_diagnostics=diagnostics,
    )


def _validate_partition_geometry(
    grid: CubeGrid,
    basins: BasinResult,
    atom_coords: np.ndarray,
) -> tuple[bool, tuple[str, ...], np.ndarray]:
    reasons: list[str] = []
    if basins.attractor_positions is None or basins.attractor_values is None:
        reasons.append(
            "basin result lacks explicit attractor positions/values"
        )
        positions = grid.points()[basins.maxima]
    else:
        positions = np.asarray(basins.attractor_positions)
    if positions.shape != (basins.maxima.size, 3):
        reasons.append("attractor positions do not match maxima")
        return False, tuple(reasons), np.empty((0, 3))
    if positions.size:
        distances = np.linalg.norm(
            positions[:, None, :] - atom_coords[None, :, :], axis=2
        )
        nuclear_radius = max(0.5, 2.0 * float(np.linalg.norm(grid.step)))
        if np.any(distances.min(axis=0) > nuclear_radius):
            reasons.append("one or more nuclei lack a captured attractor")
        nonnuclear = positions[distances.min(axis=1) > nuclear_radius]
    else:
        reasons.append("partition contains no resolved attractor")
        nonnuclear = np.empty((0, 3))
    return not reasons, tuple(reasons), nonnuclear


def _enforce_report(
    report: PopulationReport,
    nelectron: int,
    *,
    unresolved_tolerance: float,
    enforce_unresolved: bool,
    enforce_geometry: bool,
) -> PopulationReport:
    if not np.isfinite(unresolved_tolerance) or unresolved_tolerance < 0.0:
        raise PopulationError(
            "unresolved_tolerance must be finite and nonnegative"
        )
    limit = unresolved_tolerance * nelectron
    if enforce_unresolved and report.unresolved_charge > limit:
        raise UnresolvedChargeError(report, limit)
    if enforce_geometry and not report.valid_partition:
        raise InvalidPartitionError("; ".join(report.invalid_reasons))
    return report


def nested_cube_grids(
    atom_coords: np.ndarray,
    *,
    margin: float,
    finest_spacing: float,
    refinement_factors: tuple[int, ...] = (4, 2, 1),
    align: np.ndarray | None = None,
) -> tuple[CubeGrid, ...]:
    """Build truly nested lattices sharing one fixed rectangular domain.

    All coarse points are members of the finest lattice, all grids have the
    same physical endpoints, and ``align`` is a point on every lattice.
    """
    coords = np.asarray(atom_coords, dtype=float)
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not np.all(np.isfinite(coords))
    ):
        raise PopulationConvergenceError(
            "atom_coords must be finite with shape (natm, 3)"
        )
    if not np.isfinite(margin) or margin <= 0:
        raise PopulationConvergenceError("margin must be finite and positive")
    if not np.isfinite(finest_spacing) or finest_spacing <= 0:
        raise PopulationConvergenceError(
            "finest_spacing must be finite and positive"
        )
    factors = tuple(refinement_factors)
    if (
        len(factors) < 3
        or any(
            isinstance(item, bool) or not isinstance(item, int)
            for item in factors
        )
        or any(item <= 0 for item in factors)
        or factors[-1] != 1
        or any(
            left <= right or left % right
            for left, right in zip(factors, factors[1:])
        )
    ):
        raise PopulationConvergenceError(
            "refinement_factors must be at least three strictly descending "
            "divisible positive integers ending in 1"
        )
    anchor = coords[0] if align is None else np.asarray(align, dtype=float)
    if anchor.shape != (3,) or not np.all(np.isfinite(anchor)):
        raise PopulationConvergenceError(
            "align must be finite with shape (3,)"
        )
    block = factors[0] * finest_spacing
    wanted_lo = coords.min(axis=0) - margin
    wanted_hi = coords.max(axis=0) + margin
    lo = anchor - block * np.ceil((anchor - wanted_lo) / block)
    hi = anchor + block * np.ceil((wanted_hi - anchor) / block)
    finest_intervals = np.rint((hi - lo) / finest_spacing).astype(int)
    grids = []
    for factor in factors:
        shape = tuple((finest_intervals // factor + 1).tolist())
        grids.append(
            CubeGrid(
                origin=lo.copy(),
                step=np.full(3, factor * finest_spacing),
                shape=shape,
            )
        )
    return tuple(grids)


def validate_population_convergence(
    finest_report: PopulationReport,
    *,
    spacing_values: np.ndarray,
    spacing_populations: np.ndarray,
    spacing_domains: np.ndarray,
    domain_values: np.ndarray,
    domain_populations: np.ndarray,
    domain_totals: np.ndarray,
    domain_bounds: np.ndarray,
    independent_populations: np.ndarray,
    additional_domain_uncertainty: np.ndarray | None = None,
    additional_spacing_uncertainty: np.ndarray | None = None,
    additional_partition_uncertainty: np.ndarray | None = None,
    additional_total_uncertainty: float = 0.0,
    out_of_domain_tolerance: float = 1e-6,
) -> PopulationValidation:
    """Estimate D4-D6 budgets from auditable convergence sequences.

    ``spacing_domains`` records ``[lo, hi]`` for every spacing and must be
    identical: a non-fixed-domain sequence is rejected.  ``domain_bounds``
    must be monotonically expanding.  Recovery remains a separate E4 gate.
    """
    populations = np.asarray(finest_report.populations, dtype=float)
    natm = populations.size
    nelectron = finest_report.recovery_diagnostics.expected_electrons
    spacings = np.asarray(spacing_values, dtype=float)
    spacing_pops = np.asarray(spacing_populations, dtype=float)
    spacing_boxes = np.asarray(spacing_domains, dtype=float)
    domains = np.asarray(domain_values, dtype=float)
    domain_pops = np.asarray(domain_populations, dtype=float)
    totals = np.asarray(domain_totals, dtype=float)
    boxes = np.asarray(domain_bounds, dtype=float)
    independent = np.asarray(independent_populations, dtype=float)

    def extra(value: np.ndarray | None, name: str) -> np.ndarray:
        if value is None:
            return np.zeros(natm)
        result = np.asarray(value, dtype=float)
        if (
            result.shape != (natm,)
            or not np.all(np.isfinite(result))
            or np.any(result < 0.0)
        ):
            raise PopulationConvergenceError(
                f"{name} must be finite, nonnegative, and shape (natm,)"
            )
        return result

    extra_domain = extra(
        additional_domain_uncertainty, "additional_domain_uncertainty"
    )
    extra_spacing = extra(
        additional_spacing_uncertainty, "additional_spacing_uncertainty"
    )
    extra_partition = extra(
        additional_partition_uncertainty, "additional_partition_uncertainty"
    )
    if (
        not np.isfinite(additional_total_uncertainty)
        or additional_total_uncertainty < 0.0
    ):
        raise PopulationConvergenceError(
            "additional_total_uncertainty must be finite and nonnegative"
        )
    if (
        not np.isfinite(out_of_domain_tolerance)
        or out_of_domain_tolerance < 0.0
    ):
        raise PopulationConvergenceError(
            "out_of_domain_tolerance must be finite and nonnegative"
        )

    if spacings.ndim != 1 or spacings.size < 3:
        raise PopulationConvergenceError(
            "at least three spacings are required"
        )
    if not np.all(np.isfinite(spacings)) or np.any(spacings <= 0):
        raise PopulationConvergenceError(
            "spacings must be finite and positive"
        )
    if not np.all(np.diff(spacings) < 0):
        raise PopulationConvergenceError(
            "spacings must be strictly decreasing"
        )
    ratios = spacings[:-1] / spacings[1:]
    if not np.allclose(ratios, np.rint(ratios), rtol=0.0, atol=1e-12):
        raise PopulationConvergenceError(
            "spacings are not nested integer refinements"
        )
    if spacing_pops.shape != (spacings.size, natm):
        raise PopulationConvergenceError(
            "spacing_populations has the wrong shape"
        )
    if spacing_boxes.shape != (spacings.size, 2, 3):
        raise PopulationConvergenceError("spacing_domains has the wrong shape")
    if not np.allclose(spacing_boxes, spacing_boxes[0], rtol=0.0, atol=1e-12):
        raise PopulationConvergenceError(
            "spacing sequence does not use one fixed domain"
        )

    if (
        domains.ndim != 1
        or domains.size < 3
        or not np.all(np.diff(domains) > 0)
    ):
        raise PopulationConvergenceError(
            "at least three strictly expanding domain values are required"
        )
    if domain_pops.shape != (domains.size, natm):
        raise PopulationConvergenceError(
            "domain_populations has the wrong shape"
        )
    if totals.shape != (domains.size,) or boxes.shape != (domains.size, 2, 3):
        raise PopulationConvergenceError(
            "domain totals/bounds have the wrong shape"
        )
    if np.any(boxes[:, 0] > boxes[:, 1]):
        raise PopulationConvergenceError(
            "domain lower bounds exceed upper bounds"
        )
    if np.any(np.diff(boxes[:, 0], axis=0) > 1e-12) or np.any(
        np.diff(boxes[:, 1], axis=0) < -1e-12
    ):
        raise PopulationConvergenceError(
            "domain bounds are not monotonically expanding"
        )
    for name, value in (
        ("spacing_populations", spacing_pops),
        ("domain_populations", domain_pops),
        ("domain_totals", totals),
        ("independent_populations", independent),
    ):
        if not np.all(np.isfinite(value)):
            raise PopulationConvergenceError(f"{name} must be finite")
    if independent.shape != (natm,):
        raise PopulationConvergenceError(
            "independent_populations has the wrong shape"
        )
    if not np.allclose(spacing_pops[-1], populations, rtol=0.0, atol=1e-12):
        raise PopulationConvergenceError(
            "finest spacing population does not match the reported result"
        )
    if not np.allclose(domain_pops[-1], populations, rtol=0.0, atol=1e-12):
        raise PopulationConvergenceError(
            "largest-domain population does not match the reported result"
        )

    spacing_drift = np.abs(spacing_pops[-1] - spacing_pops[-2])
    domain_drift = np.abs(domain_pops[-1] - domain_pops[-2])
    domain_total_drift = float(abs(totals[-1] - totals[-2]))
    partition_drift = np.abs(populations - independent)
    uncertainty = PopulationUncertainty(
        u_domain=domain_drift
        + finest_report.out_of_domain_charge
        + extra_domain,
        u_spacing=spacing_drift + extra_spacing,
        u_partition=partition_drift
        + finest_report.unresolved_charge
        + extra_partition,
    )
    total_uncertainty = float(
        abs(spacing_pops[-1].sum() - spacing_pops[-2].sum())
        + domain_total_drift
        + abs(populations.sum() - independent.sum())
        + finest_report.unresolved_charge
        + finest_report.out_of_domain_charge
        + additional_total_uncertainty
    )
    report = with_uncertainty(
        finest_report,
        uncertainty,
        total_uncertainty=total_uncertainty,
    )
    spacing_limit = 1e-4 * np.maximum(1.0, populations)
    spacing_converged = bool(np.all(spacing_drift <= spacing_limit))
    domain_converged = bool(domain_total_drift <= 1e-4 * nelectron)
    out_of_domain_converged = bool(
        finest_report.out_of_domain_charge
        <= out_of_domain_tolerance * nelectron
    )
    budget_converged = uncertainty.passes(nelectron)
    recovery_converged = report.recovery_diagnostics.passes_99_9
    passed = bool(
        finest_report.valid_partition
        and spacing_converged
        and domain_converged
        and out_of_domain_converged
        and budget_converged
        and recovery_converged
    )
    return PopulationValidation(
        report=report,
        spacing_values=spacings.copy(),
        spacing_populations=spacing_pops.copy(),
        spacing_drift=spacing_drift,
        spacing_converged=spacing_converged,
        domain_values=domains.copy(),
        domain_populations=domain_pops.copy(),
        domain_totals=totals.copy(),
        domain_drift=domain_drift,
        domain_total_drift=domain_total_drift,
        domain_converged=domain_converged,
        out_of_domain_converged=out_of_domain_converged,
        partition_drift=partition_drift,
        budget_converged=budget_converged,
        recovery_converged=recovery_converged,
        passes=passed,
    )


def basin_populations(
    grid: CubeGrid,
    density: np.ndarray,
    basins: BasinResult,
    atom_coords: np.ndarray,
    nelectron: int,
    *,
    unresolved_tolerance: float = 1e-6,
    enforce_unresolved: bool = True,
    enforce_geometry: bool = True,
) -> PopulationReport:
    """Integrate a density over basins by voxel sums.

    Parameters
    ----------
    grid : CubeGrid
        The grid geometry.
    density : np.ndarray
        Density values, shape (npts,), C order.
    basins : BasinResult
        Output of ``assign_basins`` (on any scalar field).
    atom_coords : np.ndarray
        Atomic positions, shape (natm, 3), Bohr.
    nelectron : int
        Total electron count for the recovery ratio.

    Returns
    -------
    PopulationReport
        Per-atom populations, total, and recovery fraction.
    """
    values = np.asarray(density)
    if values.shape != (grid.npts,) or not np.all(np.isfinite(values)):
        raise PopulationError("density must be finite with shape (grid.npts,)")
    labels = np.asarray(basins.labels)
    if labels.shape != (grid.npts,):
        raise PopulationError("basin labels do not match the grid")
    resolved = labels >= 0
    owner = _basin_owners(grid, basins, atom_coords)
    per_basin = np.bincount(
        labels[resolved],
        weights=values[resolved],
        minlength=len(basins.maxima),
    ).astype(float, copy=False)
    per_basin *= grid.volume_element
    unresolved_charge = float(
        np.abs(values[~resolved]).sum() * grid.volume_element
    )
    valid, reasons, nonnuclear = _validate_partition_geometry(
        grid, basins, np.asarray(atom_coords)
    )
    report = _report(
        per_basin,
        owner,
        atom_coords.shape[0],
        nelectron,
        unresolved_charge=unresolved_charge,
        valid_partition=valid,
        invalid_reasons=reasons,
        nonnuclear_attractors=nonnuclear,
    )
    return _enforce_report(
        report,
        nelectron,
        unresolved_tolerance=unresolved_tolerance,
        enforce_unresolved=enforce_unresolved,
        enforce_geometry=enforce_geometry,
    )


def ascent_populations(
    mol,
    gradient_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    density_fn: Callable[[np.ndarray], np.ndarray],
    attractors: np.ndarray,
    nelectron: int,
    level: int = 3,
    step: float = 0.04,
    capture: float = 0.25,
    *,
    unresolved_tolerance: float = 1e-6,
    enforce_unresolved: bool = True,
    max_steps: int = 400,
) -> PopulationReport:
    """Grid-free populations: analytic-ascent partition of a Becke
    quadrature.

    Every quadrature node is assigned to a basin by tracing the
    analytic gradient of the basin field (``basins.assign_by_ascent``)
    -- no cube lattice is involved, so there is no lattice bias. The
    attractor list must contain every (3,-3) critical point of the
    field (for the systems treated here: the nuclei); non-nuclear
    attractors would need to be located separately and appended.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Molecule providing the Becke grid.
    gradient_fn : Callable
        Maps coords (n, 3) to (values (n,), gradients (n, 3)) of the
        basin field (e.g. ``fields.phi_md_gradient``).
    density_fn : Callable
        Maps coords (n, 3) to the population density (n,).
    attractors : np.ndarray
        Basin attractor positions, shape (natt, 3); attractor i is
        attributed to the atom nearest to it.
    nelectron : int
        Total electron count for the recovery ratio.
    level : int
        PySCF grid level.
    step : float
        Euler step of the ascent tracer, Bohr.
    capture : float
        Capture radius of the tracer, Bohr.

    Returns
    -------
    PopulationReport
        Per-atom populations, total, and recovery fraction.
    """
    partition = build_ascent_partition(
        mol,
        gradient_fn,
        attractors,
        level=level,
        step=step,
        capture=capture,
        max_steps=max_steps,
    )
    rho = density_fn(partition.coordinates)
    return integrate_ascent_partition(
        partition,
        rho,
        nelectron,
        unresolved_tolerance=unresolved_tolerance,
        enforce_unresolved=enforce_unresolved,
    )


def build_ascent_partition(
    mol,
    gradient_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    attractors: np.ndarray,
    *,
    level: int = 3,
    step: float = 0.04,
    capture: float = 0.25,
    max_steps: int = 400,
) -> AscentPartition:
    """Trace coarse/step-refined/final partitions on one Becke quadrature."""
    from paim4c import basins as basins_mod

    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()
    settings = (
        (2.0 * step, 2.0 * capture),
        (step, 2.0 * capture),
        (step, capture),
    )
    traces = tuple(
        basins_mod.assign_by_ascent(
            gradient_fn,
            grids.coords,
            attractors,
            step=step_value,
            capture=capture_value,
            max_steps=max_steps,
        )
        for step_value, capture_value in settings
    )
    return AscentPartition(
        coordinates=np.asarray(grids.coords),
        quadrature_weights=np.asarray(grids.weights),
        atom_coords=np.asarray(mol.atom_coords()),
        attractors=np.asarray(attractors),
        settings=settings,
        traces=traces,
        level=int(level),
        max_steps=int(max_steps),
    )


def integrate_ascent_partition(
    partition: AscentPartition,
    density: np.ndarray,
    nelectron: int,
    *,
    unresolved_tolerance: float = 1e-6,
    enforce_unresolved: bool = True,
) -> PopulationReport:
    """Integrate one density over a retained multi-resolution partition."""
    rho = np.asarray(density)
    if rho.shape != (partition.coordinates.shape[0],) or not np.all(
        np.isfinite(rho)
    ):
        raise PopulationError("density_fn returned invalid quadrature values")
    weighted = partition.quadrature_weights * rho

    def integrate(trace):
        resolved = trace.labels >= 0
        per = np.bincount(
            trace.labels[resolved],
            weights=weighted[resolved],
            minlength=partition.attractors.shape[0],
        )
        unresolved = float(np.abs(weighted[~resolved]).sum())
        return per, unresolved

    integrated = [integrate(trace) for trace in partition.traces]
    per_basin, unresolved_charge = integrated[-1]
    d = np.linalg.norm(
        partition.attractors[:, None, :] - partition.atom_coords[None, :, :],
        axis=2,
    )
    owner = d.argmin(axis=1)
    settings = partition.settings
    convergence = AscentConvergenceReport(
        requested_step=float(settings[-1][0]),
        requested_capture=float(settings[-1][1]),
        final_step=float(settings[-1][0]),
        final_capture=float(settings[-1][1]),
        step_population_delta=integrated[1][0] - integrated[0][0],
        capture_population_delta=integrated[2][0] - integrated[1][0],
        step_unresolved_delta=float(integrated[1][1] - integrated[0][1]),
        capture_unresolved_delta=float(integrated[2][1] - integrated[1][1]),
        coarse_status_counts=partition.traces[0].status_counts,
        step_status_counts=partition.traces[1].status_counts,
        final_status_counts=partition.traces[2].status_counts,
    )
    candidates = partition.traces[-1].candidate_attractors
    report = _report(
        per_basin,
        owner,
        partition.atom_coords.shape[0],
        nelectron,
        unresolved_charge=unresolved_charge,
        valid_partition=True,
        invalid_reasons=(),
        nonnuclear_attractors=candidates,
        status_counts=partition.traces[-1].status_counts,
        convergence=convergence,
    )
    return _enforce_report(
        report,
        nelectron,
        unresolved_tolerance=unresolved_tolerance,
        enforce_unresolved=enforce_unresolved,
        enforce_geometry=False,
    )


def integrate_axisymmetric_surface(
    surface: AxisymmetricSurface,
    coordinates: np.ndarray,
    quadrature_weights: np.ndarray,
    density: np.ndarray,
    attractors: np.ndarray,
    atom_coords: np.ndarray,
    nelectron: int,
    *,
    domain_bounds: np.ndarray | None = None,
    out_of_domain_tolerance: float = 1e-6,
    enforce_out_of_domain: bool = True,
) -> PopulationReport:
    """Integrate a diatomic density using a traced zero-flux separatrix.

    The meridional surface is linearly interpolated only within its retained
    radial domain.  Electron weight beyond that domain is reported and gated,
    never extrapolated or assigned to a basin.
    """
    coords = np.asarray(coordinates, dtype=float)
    weights = np.asarray(quadrature_weights, dtype=float)
    rho = np.asarray(density, dtype=float)
    targets = np.asarray(attractors, dtype=float)
    atoms = np.asarray(atom_coords, dtype=float)
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not np.all(np.isfinite(coords))
    ):
        raise PopulationError("coordinates must be finite with shape (n, 3)")
    if weights.shape != (coords.shape[0],) or not np.all(np.isfinite(weights)):
        raise PopulationError(
            "quadrature_weights must be finite with shape (n,)"
        )
    if rho.shape != (coords.shape[0],) or not np.all(np.isfinite(rho)):
        raise PopulationError("density must be finite with shape (n,)")
    if targets.shape != (2, 3) or atoms.shape != (2, 3):
        raise PopulationError(
            "axisymmetric surface integration requires two diatomic attractors/atoms"
        )
    if not np.all(np.isfinite(targets)) or not np.all(np.isfinite(atoms)):
        raise PopulationError("attractors and atom_coords must be finite")
    if (
        not np.isfinite(out_of_domain_tolerance)
        or out_of_domain_tolerance < 0.0
    ):
        raise PopulationError(
            "out_of_domain_tolerance must be finite and nonnegative"
        )

    center = np.asarray(surface.critical_point, dtype=float)
    axis = np.asarray(surface.axis, dtype=float)
    relative = coords - center
    axial = relative @ axis
    radial_vector = relative - axial[:, None] * axis
    radial = np.linalg.norm(radial_vector, axis=1)
    inside = radial <= surface.radii[-1]
    if domain_bounds is not None:
        bounds = np.asarray(domain_bounds, dtype=float)
        if (
            bounds.shape != (2, 3)
            or not np.all(np.isfinite(bounds))
            or np.any(bounds[0] > bounds[1])
        ):
            raise PopulationError(
                "domain_bounds must be finite with shape (2, 3) and lo <= hi"
            )
        inside &= np.all((coords >= bounds[0]) & (coords <= bounds[1]), axis=1)
    boundary = np.empty(coords.shape[0])
    boundary[inside] = np.interp(
        radial[inside], surface.radii, surface.axial_offsets
    )
    target_axial = (targets - center) @ axis
    order = np.argsort(target_axial)
    labels = np.full(coords.shape[0], -1, dtype=np.int64)
    labels[inside & (axial <= boundary)] = int(order[0])
    labels[inside & (axial > boundary)] = int(order[1])
    weighted = weights * rho
    out_of_domain_charge = float(np.abs(weighted[~inside]).sum())
    limit = out_of_domain_tolerance * nelectron
    if enforce_out_of_domain and out_of_domain_charge > limit:
        raise OutOfDomainChargeError(out_of_domain_charge, limit)
    per_basin = np.bincount(
        labels[inside], weights=weighted[inside], minlength=2
    )
    owner = np.linalg.norm(
        targets[:, None, :] - atoms[None, :, :], axis=2
    ).argmin(axis=1)
    report = _report(
        per_basin,
        owner,
        2,
        nelectron,
        out_of_domain_charge=out_of_domain_charge,
        valid_partition=True,
    )
    return _enforce_report(
        report,
        nelectron,
        unresolved_tolerance=0.0,
        enforce_unresolved=True,
        enforce_geometry=False,
    )


def quadrature_populations(
    mol,
    grid: CubeGrid,
    basins: BasinResult,
    density_fn: Callable[[np.ndarray], np.ndarray],
    nelectron: int,
    level: int = 3,
    *,
    unresolved_tolerance: float = 1e-6,
    out_of_domain_tolerance: float = 1e-6,
    enforce_unresolved: bool = True,
    enforce_out_of_domain: bool = True,
    enforce_geometry: bool = True,
) -> PopulationReport:
    """Integrate a density over basins on a molecular quadrature.

    Basin membership of each quadrature point is looked up from the
    nearest cube voxel.  Points outside the cube are never clipped: their
    absolute electron weight is measured separately and is gated against
    ``out_of_domain_tolerance * nelectron``.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Molecule providing the Becke grid.
    grid : CubeGrid
        The cube grid whose basin labels are used.
    basins : BasinResult
        Output of ``assign_basins``.
    density_fn : Callable
        Maps coords (npts, 3) to density values (npts,).
    nelectron : int
        Total electron count for the recovery ratio.
    level : int
        PySCF grid level.

    Returns
    -------
    PopulationReport
        Per-atom populations, total, and recovery fraction.
    """
    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.build()

    rho = density_fn(grids.coords)
    rho = np.asarray(rho)
    if rho.shape != (grids.coords.shape[0],) or not np.all(np.isfinite(rho)):
        raise PopulationError("density_fn returned invalid quadrature values")
    weighted = grids.weights * rho
    frac = (grids.coords - grid.origin) / grid.step
    idx = np.rint(frac).astype(np.int64)
    upper = grid.origin + grid.step * (np.asarray(grid.shape) - 1)
    inside = np.all(
        (grids.coords >= grid.origin) & (grids.coords <= upper), axis=1
    )
    labels = np.full(idx.shape[0], -1, dtype=np.int64)
    inside_index = idx[inside]
    flat = (
        inside_index[:, 0] * grid.shape[1] + inside_index[:, 1]
    ) * grid.shape[2] + inside_index[:, 2]
    labels[inside] = basins.labels[flat]
    out_of_domain_charge = float(np.abs(weighted[~inside]).sum())
    if (
        not np.isfinite(out_of_domain_tolerance)
        or out_of_domain_tolerance < 0.0
    ):
        raise PopulationError(
            "out_of_domain_tolerance must be finite and nonnegative"
        )
    out_of_domain_limit = out_of_domain_tolerance * nelectron
    if enforce_out_of_domain and out_of_domain_charge > out_of_domain_limit:
        raise OutOfDomainChargeError(out_of_domain_charge, out_of_domain_limit)
    resolved = inside & (labels >= 0)
    unresolved = inside & (labels < 0)
    per_basin = np.bincount(
        labels[resolved],
        weights=weighted[resolved],
        minlength=len(basins.maxima),
    )
    unresolved_charge = float(np.abs(weighted[unresolved]).sum())
    atom_coords = mol.atom_coords()
    owner = _basin_owners(grid, basins, atom_coords)
    valid, reasons, nonnuclear = _validate_partition_geometry(
        grid, basins, atom_coords
    )
    report = _report(
        per_basin,
        owner,
        atom_coords.shape[0],
        nelectron,
        unresolved_charge=unresolved_charge,
        out_of_domain_charge=out_of_domain_charge,
        valid_partition=valid,
        invalid_reasons=reasons,
        nonnuclear_attractors=nonnuclear,
    )
    return _enforce_report(
        report,
        nelectron,
        unresolved_tolerance=unresolved_tolerance,
        enforce_unresolved=enforce_unresolved,
        enforce_geometry=enforce_geometry,
    )
