"""TASK-08 HCl/HI population validation with explicit D4-D6 budgets.

The primary diatomic partition is the independently traced axisymmetric
zero-flux surface.  Its radial mesh is refined on one fixed box and the box
is expanded separately.  Analytic ascent on the same finest Becke quadrature
is the independent partition-method comparator.  This specialization is not
a general-polyatomic separatrix implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from paim4c import basins, cube, fields, populations, provenance, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL
STUDIES_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = STUDIES_DIR / "results" / "task07_pr13"
DEFAULT_OUTPUT = STUDIES_DIR / "results" / "task08_population"
SYSTEMS = {
    "HCl": {
        "atom": "H 0 0 0; Cl 0 0 2.4086",
        "basis": "unc-cc-pvdz",
        "ascent_level": 5,
    },
    "HI": {
        "atom": "H 0 0 0; I 0 0 3.041",
        "basis": "unc-sto-3g",
        "ascent_level": 3,
    },
}
RADIAL_STEPS = (0.04, 0.02, 0.01)
RADIAL_EXTENTS = (4.5, 5.5, 6.5)
BOX_MARGINS = (5.5, 6.5, 7.5)
QUADRATURE_LEVELS = (3, 4, 5)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_json(value):
    """Replace legacy non-finite diagnostics by explicit JSON nulls."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _strict_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_strict_json(item) for item in value]
    return value


def _bounds(atom_coords: np.ndarray, margin: float) -> np.ndarray:
    return np.stack(
        (atom_coords.min(axis=0) - margin, atom_coords.max(axis=0) + margin)
    )


def _grid(mol, level: int) -> tuple[np.ndarray, np.ndarray]:
    becke = dft.gen_grid.Grids(mol)
    becke.level = level
    becke.build()
    return np.asarray(becke.coords), np.asarray(becke.weights)


def _report_dict(report: populations.PopulationReport) -> dict:
    recovery = asdict(report.recovery_diagnostics)
    recovery["total_uncertainty"] = (
        report.recovery_diagnostics.total_uncertainty
        if np.isfinite(report.recovery_diagnostics.total_uncertainty)
        else None
    )
    uncertainty = report.uncertainty
    return {
        "populations_e": report.populations.tolist(),
        "total_e": report.total,
        "recovery_fraction_symmetric": report.recovery,
        "recovery": recovery,
        "uncertainty": {
            "u_domain_e": uncertainty.u_domain.tolist()
            if uncertainty.estimated
            else None,
            "u_spacing_e": uncertainty.u_spacing.tolist()
            if uncertainty.estimated
            else None,
            "u_partition_e": uncertainty.u_partition.tolist()
            if uncertainty.estimated
            else None,
            "conservative_sum_e": uncertainty.total.tolist()
            if uncertainty.estimated
            else None,
            "estimated": uncertainty.estimated,
        },
        "unresolved_charge_e": report.unresolved_charge,
        "out_of_domain_charge_e": report.out_of_domain_charge,
        "valid_partition": report.valid_partition,
    }


def _surface_report(
    mol,
    mf,
    critical_point: np.ndarray,
    coords: np.ndarray,
    weights: np.ndarray,
    *,
    radial_extent: float,
    radial_step: float,
    domain_bounds: np.ndarray,
) -> tuple[populations.PopulationReport, basins.AxisymmetricSurface]:
    def field(points):
        return fields.phi_md_gradient(mf, points)

    surface = basins.trace_axisymmetric_surface(
        field,
        critical_point,
        np.array([0.0, 0.0, 1.0]),
        radial_extent=radial_extent,
        radial_step=radial_step,
    )
    rho = fields.rho_dirac(mf, coords, small_basis_convention=PHYSICAL)
    report = populations.integrate_axisymmetric_surface(
        surface,
        coords,
        weights,
        rho,
        mol.atom_coords(),
        mol.atom_coords(),
        mol.nelectron,
        domain_bounds=domain_bounds,
        enforce_out_of_domain=False,
    )
    return report, surface


def _ascent_comparator(
    name: str,
    molecule,
    mf,
    prior: dict,
    cached_hi_trace: Path | None,
    cached_hcl_result: Path | None,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Run the independent tracer or consume its retained HI discriminator."""
    if name == "HCl" and cached_hcl_result is not None:
        cached_row = json.loads(cached_hcl_result.read_text())
        payload = cached_row["ascent_comparator"]
        payload["retained_comparator"] = {
            "path": str(cached_hcl_result),
            "sha256_before_reannotation": _sha256(cached_hcl_result),
        }
        return (
            np.asarray(payload["populations_e"], dtype=float),
            np.asarray(payload["trace_uncertainty_e"], dtype=float),
            float(payload["unresolved_charge_e"]),
            payload,
        )
    if name == "HI" and cached_hi_trace is not None:
        cached = json.loads(cached_hi_trace.read_text())
        expected = {
            "level": 3,
            "step_bohr": 0.01,
            "capture_bohr": 0.125,
            "max_steps": 800,
        }
        if cached["settings"] != expected:
            raise RuntimeError("cached HI trace settings do not match TASK-08")
        result = np.asarray(cached["populations_e"], dtype=float)
        step_delta = np.asarray(cached["step_0.01_minus_0.02_e"], dtype=float)
        capture_delta = np.asarray(
            cached["prior_capture_delta_e"], dtype=float
        )
        unresolved = float(cached["unresolved_charge_e"])
        trace_uncertainty = (
            np.abs(step_delta) + np.abs(capture_delta) + unresolved
        )
        total = float(cached["total_e"])
        absolute_error = abs(total - molecule.nelectron)
        payload = {
            "populations_e": result.tolist(),
            "total_e": total,
            "recovery_fraction_symmetric": 1.0
            - absolute_error / molecule.nelectron,
            "unresolved_charge_e": unresolved,
            "valid_partition": True,
            "step_population_delta_e": step_delta.tolist(),
            "capture_population_delta_e": capture_delta.tolist(),
            "trace_uncertainty_e": trace_uncertainty.tolist(),
            "settings": expected,
            "status_counts": cached["status_counts"],
            "retained_trace": {
                "path": str(cached_hi_trace),
                "sha256": _sha256(cached_hi_trace),
            },
            "capture_refinement_failure": (
                "capture=0.0625 Bohr rejected: grad_phi_md normalized imaginary "
                "residual 9.094947e-13 > 5e-13"
            ),
        }
        return result, trace_uncertainty, unresolved, payload

    ascent_level = int(SYSTEMS[name]["ascent_level"])
    partition = populations.build_ascent_partition(
        molecule,
        lambda points: fields.phi_md_gradient(mf, points),
        molecule.atom_coords(),
        level=ascent_level,
        step=0.01,
        capture=0.0625,
        max_steps=800,
    )
    density = fields.rho_dirac(
        mf, partition.coordinates, small_basis_convention=PHYSICAL
    )
    report = populations.integrate_ascent_partition(
        partition, density, molecule.nelectron
    )
    if report.convergence is None:
        raise RuntimeError("ascent comparator lacks convergence metadata")
    trace_uncertainty = (
        np.abs(report.convergence.step_population_delta)
        + np.abs(report.convergence.capture_population_delta)
        + report.unresolved_charge
    )
    payload = {
        **_report_dict(report),
        "step_population_delta_e": report.convergence.step_population_delta.tolist(),
        "capture_population_delta_e": report.convergence.capture_population_delta.tolist(),
        "trace_uncertainty_e": trace_uncertainty.tolist(),
        "settings": [list(item) for item in partition.settings],
        "level": partition.level,
        "max_steps": partition.max_steps,
    }
    return (
        report.populations,
        trace_uncertainty,
        report.unresolved_charge,
        payload,
    )


def run_system(
    name: str,
    input_dir: Path,
    output_dir: Path,
    *,
    cached_hi_trace: Path | None = None,
    cached_hcl_result: Path | None = None,
) -> dict:
    specification = SYSTEMS[name]
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    molecule = gto.M(
        atom=specification["atom"],
        basis=specification["basis"],
        unit="Bohr",
        verbose=0,
    )
    source_checkpoint = input_dir / "checkpoints" / f"{name.lower()}_c0.chk"
    source_measurement = input_dir / f"{name.lower()}_pr13.json"
    prior = json.loads(source_measurement.read_text())
    critical_point = np.asarray(
        prior["critical_points"]["phi_md_axis"]["coordinates_bohr"]
    )
    started = time.time()
    print(f"{name}: loading TASK-07 checkpoint", flush=True)
    mf = provenance.load_dhf_checkpoint(molecule, source_checkpoint)
    retained_checkpoint = checkpoint_dir / f"{name.lower()}_c0.chk"
    provenance.save_dhf_checkpoint(mf, retained_checkpoint)
    record = provenance.get_wavefunction_record(mf)

    quadratures = {
        level: _grid(molecule, level) for level in QUADRATURE_LEVELS
    }
    finest_coords, finest_weights = quadratures[QUADRATURE_LEVELS[-1]]
    atom_coords = molecule.atom_coords()
    fixed_bounds = _bounds(atom_coords, BOX_MARGINS[-1])

    spacing_reports = []
    spacing_flux = []
    print(f"{name}: radial fixed-domain refinement", flush=True)
    for radial_step in RADIAL_STEPS:
        report, surface = _surface_report(
            molecule,
            mf,
            critical_point,
            finest_coords,
            finest_weights,
            radial_extent=RADIAL_EXTENTS[-1],
            radial_step=radial_step,
            domain_bounds=fixed_bounds,
        )
        spacing_reports.append(report)
        spacing_flux.append(
            asdict(
                basins.axisymmetric_surface_flux(
                    surface,
                    lambda points: fields.phi_md_gradient(mf, points),
                    angular_samples=12,
                )
            )
        )

    domain_reports = []
    print(f"{name}: domain expansion", flush=True)
    for radial_extent, margin in zip(RADIAL_EXTENTS, BOX_MARGINS):
        report, _ = _surface_report(
            molecule,
            mf,
            critical_point,
            finest_coords,
            finest_weights,
            radial_extent=radial_extent,
            radial_step=RADIAL_STEPS[-1],
            domain_bounds=_bounds(atom_coords, margin),
        )
        domain_reports.append(report)

    quadrature_reports = []
    print(f"{name}: quadrature-level refinement", flush=True)
    for level in QUADRATURE_LEVELS:
        coords, weights = quadratures[level]
        report, _ = _surface_report(
            molecule,
            mf,
            critical_point,
            coords,
            weights,
            radial_extent=RADIAL_EXTENTS[-1],
            radial_step=RADIAL_STEPS[-1],
            domain_bounds=fixed_bounds,
        )
        quadrature_reports.append(report)

    print(f"{name}: fine analytic-ascent comparator", flush=True)
    (
        ascent_populations,
        trace_uncertainty,
        ascent_unresolved,
        ascent_payload,
    ) = _ascent_comparator(
        name,
        molecule,
        mf,
        prior,
        cached_hi_trace,
        cached_hcl_result,
    )
    quadrature_drift = np.abs(
        quadrature_reports[-1].populations - quadrature_reports[-2].populations
    )
    quadrature_total_drift = abs(
        quadrature_reports[-1].total - quadrature_reports[-2].total
    )
    spacing_populations = np.stack(
        [report.populations for report in spacing_reports]
    )
    domain_populations = np.stack(
        [report.populations for report in domain_reports]
    )
    fixed_domains = np.repeat(fixed_bounds[None, :, :], 3, axis=0)
    domain_bounds = np.stack(
        [_bounds(atom_coords, margin) for margin in BOX_MARGINS]
    )
    validation = populations.validate_population_convergence(
        spacing_reports[-1],
        spacing_values=np.asarray(RADIAL_STEPS),
        spacing_populations=spacing_populations,
        spacing_domains=fixed_domains,
        domain_values=np.asarray(BOX_MARGINS),
        domain_populations=domain_populations,
        domain_totals=np.asarray([report.total for report in domain_reports]),
        domain_bounds=domain_bounds,
        independent_populations=ascent_populations,
        additional_spacing_uncertainty=quadrature_drift,
        additional_partition_uncertainty=trace_uncertainty,
        additional_total_uncertainty=(
            quadrature_total_drift + ascent_unresolved
        ),
    )
    h_reference_consistent = (
        bool(
            abs(validation.report.populations[0] - 0.733)
            <= 0.001 + validation.report.uncertainty.total[0]
        )
        if name == "HCl"
        else None
    )
    result = {
        "system": name,
        "method": "DHF",
        "basis": specification["basis"],
        "nelectron": molecule.nelectron,
        "geometry_bohr": atom_coords.tolist(),
        "code_revision": cube._source_tree_revision(),
        "wavefunction_record": json.loads(record.to_json()),
        "checkpoint": {
            "path": str(retained_checkpoint),
            "sha256": _sha256(retained_checkpoint),
        },
        "primary_partition": "axisymmetric zero-flux surface (diatomic)",
        "independent_partition": "analytic normalized-gradient ascent",
        "spacing_sequence": {
            "radial_steps_bohr": list(RADIAL_STEPS),
            "fixed_domain_bohr": fixed_bounds.tolist(),
            "populations_e": spacing_populations.tolist(),
            "flux": spacing_flux,
            "finest_drift_e": validation.spacing_drift.tolist(),
            "converged_D4": validation.spacing_converged,
        },
        "domain_sequence": {
            "radial_extents_bohr": list(RADIAL_EXTENTS),
            "box_margins_bohr": list(BOX_MARGINS),
            "bounds_bohr": domain_bounds.tolist(),
            "populations_e": domain_populations.tolist(),
            "totals_e": validation.domain_totals.tolist(),
            "finest_population_drift_e": validation.domain_drift.tolist(),
            "finest_total_drift_e": validation.domain_total_drift,
            "converged_D5": validation.domain_converged,
        },
        "quadrature_sequence": {
            "levels": list(QUADRATURE_LEVELS),
            "populations_e": [
                report.populations.tolist() for report in quadrature_reports
            ],
            "totals_e": [report.total for report in quadrature_reports],
            "finest_drift_e": quadrature_drift.tolist(),
        },
        "ascent_comparator": ascent_payload,
        "budgeted_result": _report_dict(validation.report),
        "validation": {
            "spacing_converged": validation.spacing_converged,
            "domain_converged": validation.domain_converged,
            "out_of_domain_converged": validation.out_of_domain_converged,
            "budget_converged": validation.budget_converged,
            "recovery_converged": validation.recovery_converged,
            "all_gates_pass": validation.passes,
            "H_population_consistent_with_0.733(1)": h_reference_consistent,
        },
        "limitations": [
            "axisymmetric separatrix is specialized to diatomics",
            "radial, box, quadrature, and independent-partition errors are all retained",
        ],
        "elapsed_seconds": time.time() - started,
    }
    destination = output_dir / f"{name.lower()}_task08.json"
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(f"{name}: wrote {destination}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("systems", nargs="*", choices=tuple(SYSTEMS))
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hi-fine-trace", type=Path)
    parser.add_argument("--hcl-ascent-cache", type=Path)
    parser.add_argument("--merge-only", action="store_true")
    arguments = parser.parse_args()
    selected = arguments.systems or list(SYSTEMS)
    if arguments.merge_only:
        results = []
        for name in selected:
            path = arguments.output / f"{name.lower()}_task08.json"
            result = _strict_json(json.loads(path.read_text()))
            path.write_text(
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
                + "\n"
            )
            results.append(result)
    else:
        results = [
            run_system(
                name,
                arguments.input,
                arguments.output,
                cached_hi_trace=arguments.hi_fine_trace,
                cached_hcl_result=arguments.hcl_ascent_cache,
            )
            for name in selected
        ]
    if len(results) == len(SYSTEMS):
        combined = arguments.output / "task08_measurements.json"
        combined.write_text(
            json.dumps(results, indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        )
        print(f"wrote {combined}", flush=True)


if __name__ == "__main__":
    main()
