"""TASK-07 PR13: refined CP and adaptive-ascent PAIM4 impact measurements.

The system definitions reproduce the original PAIM4 audit scope: HCl/HBr use
unc-cc-pVDZ and HI uses unc-STO-3G. This is an implementation-impact study,
not a reproduction of the papers' dyall.cv3z numerical table.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pyscf import gto

from paim4c import (
    audit_fields,
    basins,
    critical_points,
    cube,
    dhf,
    fields,
    grid,
    populations,
    provenance,
    raw_fields,
)


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL
STUDIES_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = STUDIES_DIR / "results" / "task07_pr13"
SYSTEMS = {
    "HCl": {
        "atom": "H 0 0 0; Cl 0 0 2.4086",
        "basis": "unc-cc-pvdz",
        "bond_length": 2.4086,
    },
    "HBr": {
        "atom": "H 0 0 0; Br 0 0 2.673",
        "basis": "unc-cc-pvdz",
        "bond_length": 2.673,
    },
    "HI": {
        "atom": "H 0 0 0; I 0 0 3.041",
        "basis": "unc-sto-3g",
        "bond_length": 3.041,
    },
}


def _critical_point_dict(record):
    return {
        "coordinates_bohr": record.coordinates.tolist(),
        "value_a0^-3": record.value,
        "gradient_norm_a0^-4": record.gradient_norm,
        "hessian_a0^-5": record.hessian.tolist(),
        "hessian_eigenvalues_a0^-5": record.hessian_eigenvalues.tolist(),
        "coordinate_uncertainty_bohr": record.uncertainty,
        "hessian_uncertainty_a0^-5": record.hessian_uncertainty,
        "rank": record.rank,
        "signature": record.signature,
        "classification": record.classification,
        "method": record.method,
        "iterations": record.iterations,
    }


def _population_dict(report):
    convergence = report.convergence
    if convergence is None:
        raise RuntimeError("ascent result lacks its convergence report")
    uncertainty = (
        np.abs(convergence.step_population_delta)
        + np.abs(convergence.capture_population_delta)
        + report.unresolved_charge
    )
    return {
        "populations_e": report.populations.tolist(),
        "total_e": report.total,
        "recovery": report.recovery,
        "unresolved_charge_e": report.unresolved_charge,
        "unresolved_fraction": report.unresolved_fraction,
        "trace_uncertainty_e": uncertainty.tolist(),
        "status_counts": report.status_counts,
        "candidate_nonnuclear_attractors": (
            0
            if report.nonnuclear_attractors is None
            else int(report.nonnuclear_attractors.shape[0])
        ),
        "convergence": {
            "requested_step_bohr": convergence.requested_step,
            "requested_capture_bohr": convergence.requested_capture,
            "step_population_delta_e": convergence.step_population_delta.tolist(),
            "capture_population_delta_e": convergence.capture_population_delta.tolist(),
            "step_unresolved_delta_e": convergence.step_unresolved_delta,
            "capture_unresolved_delta_e": convergence.capture_unresolved_delta,
            "coarse_status_counts": convergence.coarse_status_counts,
            "step_status_counts": convergence.step_status_counts,
            "final_status_counts": convergence.final_status_counts,
        },
    }


def _hydrogen_uncertainty(report):
    convergence = report.convergence
    if convergence is None:
        raise RuntimeError("ascent result lacks convergence")
    return float(
        abs(convergence.step_population_delta[0])
        + abs(convergence.capture_population_delta[0])
        + report.unresolved_charge
    )


def _difference_uncertainty(left, right):
    left_convergence = left.convergence
    right_convergence = right.convergence
    if left_convergence is None or right_convergence is None:
        raise RuntimeError("ascent result lacks convergence")
    step_difference = (
        left_convergence.step_population_delta[0]
        - right_convergence.step_population_delta[0]
    )
    capture_difference = (
        left_convergence.capture_population_delta[0]
        - right_convergence.capture_population_delta[0]
    )
    return float(
        abs(step_difference)
        + abs(capture_difference)
        + left.unresolved_charge
        + right.unresolved_charge
    )


def _load_or_run(mol, checkpoint: Path):
    if checkpoint.exists():
        return provenance.load_dhf_checkpoint(mol, checkpoint)
    mf = dhf.run_dhf(mol, conv_tol=1e-9)
    provenance.save_dhf_checkpoint(mf, checkpoint)
    return mf


def _bond_cp(field, bond_length):
    origin = np.zeros(3)
    axis = np.array([0.0, 0.0, 1.0])
    brackets = critical_points.find_axis_brackets(
        field,
        origin,
        axis,
        (0.05, bond_length - 0.05),
        samples=513,
    )
    records = [
        critical_points.refine_axis_root(field, origin, axis, bracket)
        for bracket in brackets
    ]
    bonds = [
        record for record in records if record.classification == "bond_(3,-1)"
    ]
    if not bonds:
        raise RuntimeError("no (3,-1) axial bond critical point was refined")
    return bonds[-1], brackets


def _three_dimensional_cp(field, axis_record):
    lattice = grid.CubeGrid(
        origin=axis_record.coordinates - 0.04,
        step=np.full(3, 0.02),
        shape=(5, 5, 5),
    )
    _, gradients = field(lattice.points())
    seeds = critical_points.grid_candidate_seeds(lattice, gradients)
    records = critical_points.search_critical_points(field, seeds)
    if not records:
        raise RuntimeError("3D grid candidates did not refine to a CP")
    return min(
        records,
        key=lambda record: np.linalg.norm(
            record.coordinates - axis_record.coordinates
        ),
    )


def run_system(name: str, output: Path) -> dict:
    specification = SYSTEMS[name]
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    mol = gto.M(
        atom=specification["atom"],
        basis=specification["basis"],
        unit="Bohr",
        verbose=0,
    )
    print(f"{name}: loading/running DHF", flush=True)
    started = time.time()
    mf = _load_or_run(mol, checkpoint_dir / f"{name.lower()}_c0.chk")
    record = provenance.get_wavefunction_record(mf)

    def phi_md(points):
        return fields.phi_md_gradient(mf, points)

    def rho_dirac(points):
        return fields.rho_dirac_gradient(
            mf, points, small_basis_convention=PHYSICAL
        )

    def phi_paim4(points):
        return audit_fields.phi_paim4_gradient(mf, points)

    print(f"{name}: refining axial and 3D critical points", flush=True)
    cp_md, brackets_md = _bond_cp(phi_md, specification["bond_length"])
    cp_rho, brackets_rho = _bond_cp(rho_dirac, specification["bond_length"])
    cp_paim4, brackets_paim4 = _bond_cp(
        phi_paim4, specification["bond_length"]
    )
    cp_md_3d = _three_dimensional_cp(phi_md, cp_md)
    cp_rho_3d = _three_dimensional_cp(rho_dirac, cp_rho)

    surface_data = None
    if name == "HCl":
        print("HCl: converging zero-flux separatrix", flush=True)
        surface_data = {}
        for radial_step in (0.04, 0.02, 0.01):
            surface = basins.trace_axisymmetric_surface(
                phi_md,
                cp_md.coordinates,
                np.array([0.0, 0.0, 1.0]),
                radial_extent=3.5,
                radial_step=radial_step,
            )
            flux = basins.axisymmetric_surface_flux(
                surface, phi_md, angular_samples=12
            )
            surface_data[f"radial_step_{radial_step:g}"] = asdict(flux)
        surface_data["accepted_eta_rms"] = surface_data["radial_step_0.02"][
            "eta_rms"
        ]
        surface_data["fine_eta_rms"] = surface_data["radial_step_0.01"][
            "eta_rms"
        ]

    print(f"{name}: tracing phi_md adaptive-ascent partition", flush=True)
    partition_md = populations.build_ascent_partition(
        mol,
        phi_md,
        mol.atom_coords(),
        level=3,
        step=0.02,
        capture=0.125,
        max_steps=400,
    )
    print(f"{name}: tracing phi_paim4 adaptive-ascent partition", flush=True)
    partition_paim4 = populations.build_ascent_partition(
        mol,
        phi_paim4,
        mol.atom_coords(),
        level=3,
        step=0.02,
        capture=0.125,
        max_steps=400,
    )
    if not np.array_equal(
        partition_md.coordinates, partition_paim4.coordinates
    ) or not np.array_equal(
        partition_md.quadrature_weights,
        partition_paim4.quadrature_weights,
    ):
        raise RuntimeError(
            "independent partitions do not share one quadrature"
        )

    primary = fields.dirac_fields(
        mf,
        partition_md.coordinates,
        small_basis_convention=PHYSICAL,
    )
    audit = audit_fields.evaluate_paim4_audit_fields(
        mf,
        partition_md.coordinates,
        small_basis_convention=PHYSICAL,
    )
    rho_paim4 = primary.rho_large + audit.rho_ss_nospin
    true_md = populations.integrate_ascent_partition(
        partition_md, primary.rho_dirac, mol.nelectron
    )
    paim_density_md = populations.integrate_ascent_partition(
        partition_md, rho_paim4, mol.nelectron
    )
    true_paim4 = populations.integrate_ascent_partition(
        partition_paim4, primary.rho_dirac, mol.nelectron
    )

    cp_shift = float(cp_paim4.coordinates[2] - cp_md.coordinates[2])
    cp_shift_uncertainty = float(cp_paim4.uncertainty + cp_md.uncertainty)
    basin_shift = float(true_paim4.populations[0] - true_md.populations[0])
    basin_shift_uncertainty = _difference_uncertainty(true_paim4, true_md)
    density_shift = float(
        paim_density_md.populations[0] - true_md.populations[0]
    )
    density_shift_uncertainty = _difference_uncertainty(
        paim_density_md, true_md
    )
    result = {
        "system": name,
        "geometry_bohr": mol.atom_coords().tolist(),
        "atomic_numbers": mol.atom_charges().tolist(),
        "basis": specification["basis"],
        "method": "DHF",
        "code_revision": cube._source_tree_revision(),
        "light_speed_au": record.light_speed,
        "nelectron": mol.nelectron,
        "scf_energy_hartree": float(mf.e_tot),
        "wavefunction_record": json.loads(record.to_json()),
        "critical_points": {
            "phi_md_axis": _critical_point_dict(cp_md),
            "phi_md_3d": _critical_point_dict(cp_md_3d),
            "rho_dirac_axis": _critical_point_dict(cp_rho),
            "rho_dirac_3d": _critical_point_dict(cp_rho_3d),
            "phi_paim4_axis": _critical_point_dict(cp_paim4),
            "brackets": {
                "phi_md": brackets_md,
                "rho_dirac": brackets_rho,
                "phi_paim4": brackets_paim4,
            },
        },
        "surface_flux": surface_data,
        "populations": {
            "true_density_phi_md_basin": _population_dict(true_md),
            "true_density_phi_paim4_basin": _population_dict(true_paim4),
            "paim4_density_phi_md_common_basin": _population_dict(
                paim_density_md
            ),
        },
        "pr13_differences": {
            "phi_paim4_minus_phi_md_bcp_bohr": cp_shift,
            "bcp_uncertainty_bohr": cp_shift_uncertainty,
            "phi_paim4_minus_phi_md_H_population_e": basin_shift,
            "basin_shift_trace_uncertainty_e": basin_shift_uncertainty,
            "paim4_minus_true_density_H_population_common_basin_e": density_shift,
            "density_shift_trace_uncertainty_e": density_shift_uncertainty,
        },
        "elapsed_seconds": time.time() - started,
        "uncertainty_scope": (
            "CP brackets/Hessian residuals and ascent step/capture/unresolved "
            "weight only; full quadrature/domain/spacing budgets are TASK-08"
        ),
    }
    path = output / f"{name.lower()}_pr13.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        f"{name}: wrote {path} in {result['elapsed_seconds']:.1f} s",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "systems",
        nargs="*",
        choices=tuple(SYSTEMS),
        default=None,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--merge-only", action="store_true")
    arguments = parser.parse_args()
    selected = list(arguments.systems) if arguments.systems else list(SYSTEMS)
    if arguments.merge_only:
        results = [
            json.loads(
                (arguments.output / f"{name.lower()}_pr13.json").read_text()
            )
            for name in selected
        ]
        revision = cube._source_tree_revision()
        for row in results:
            row["code_revision"] = revision
            path = arguments.output / f"{row['system'].lower()}_pr13.json"
            path.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    else:
        results = [run_system(name, arguments.output) for name in selected]
    if len(results) == len(SYSTEMS):
        combined = arguments.output / "pr13_measurements.json"
        combined.write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
        print(f"wrote {combined}", flush=True)


if __name__ == "__main__":
    main()
