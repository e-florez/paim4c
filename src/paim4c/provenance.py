"""Durable, verified provenance for wave functions and field artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np

from paim4c import raw_fields
from pyscf import __version__ as PYSCF_VERSION
from pyscf import lib, scf


SCHEMA_VERSION = 1
MASS_CONVENTION = "electron_mass_in_hartree_atomic_units"
RECORD_JSON_KEY = "paim4c/wavefunction_record_json"
RECORD_CHECKSUM_KEY = "paim4c/wavefunction_record_checksum"
ARTIFACT_PREFIX = "__paim4c_"
ARTIFACT_RECORD_JSON = f"{ARTIFACT_PREFIX}record_json"
ARTIFACT_RECORD_CHECKSUM = f"{ARTIFACT_PREFIX}record_checksum"
ARTIFACT_SOURCE_CHECKSUM = f"{ARTIFACT_PREFIX}source_checksum"
ARTIFACT_CHECKSUM = f"{ARTIFACT_PREFIX}artifact_checksum"


class ProvenanceError(ValueError):
    """Base class for missing, conflicting, or corrupt provenance."""


class MissingProvenanceError(ProvenanceError):
    """Required provenance is absent."""


class ProvenanceConflictError(ProvenanceError):
    """A caller-provided value conflicts with authoritative provenance."""


class ProvenanceIntegrityError(ProvenanceError):
    """Persisted provenance or its scientific source fails verification."""


@dataclass(slots=True, frozen=True)
class WavefunctionRecord:
    """Complete scientific identity of one converged DHF wave function."""

    schema_version: int
    run_id: str
    light_speed: float
    mass: float
    mass_convention: str
    small_basis: raw_fields.SmallBasisMetadata
    geometry_bohr: tuple[tuple[float, float, float], ...]
    atomic_numbers: tuple[int, ...]
    charge: int
    spin: int
    nelectron: int
    basis_label: str
    basis_identity: str
    occupations: tuple[float, ...]
    scf_method: str
    scf_converged: bool
    scf_conv_tol: float
    scf_max_cycle: int
    total_energy: float
    orbital_energies: tuple[float, ...]
    source_checksum: str
    package_version: str
    pyscf_version: str

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON representation used in every artifact."""
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "light_speed": self.light_speed,
            "mass": self.mass,
            "mass_convention": self.mass_convention,
            "small_basis": {
                "convention": self.small_basis.convention.value,
                "mass": self.small_basis.mass,
                "light_speed": self.small_basis.light_speed,
                "external_density_scale": (
                    self.small_basis.external_density_scale
                ),
                "k_operator": self.small_basis.k_operator,
            },
            "geometry_bohr": [list(row) for row in self.geometry_bohr],
            "atomic_numbers": list(self.atomic_numbers),
            "charge": self.charge,
            "spin": self.spin,
            "nelectron": self.nelectron,
            "basis_label": self.basis_label,
            "basis_identity": self.basis_identity,
            "occupations": list(self.occupations),
            "scf_method": self.scf_method,
            "scf_converged": self.scf_converged,
            "scf_conv_tol": self.scf_conv_tol,
            "scf_max_cycle": self.scf_max_cycle,
            "total_energy": self.total_energy,
            "orbital_energies": list(self.orbital_energies),
            "source_checksum": self.source_checksum,
            "package_version": self.package_version,
            "pyscf_version": self.pyscf_version,
        }

    def to_json(self) -> str:
        """Serialize without whitespace and with deterministic key order."""
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        )

    @classmethod
    def from_json(cls, serialized: str) -> WavefunctionRecord:
        """Restore and type-check a persisted record."""
        try:
            data = json.loads(serialized)
            small_data = data["small_basis"]
            small_basis = raw_fields.SmallBasisMetadata(
                convention=raw_fields.SmallBasisConvention(
                    small_data["convention"]
                ),
                mass=float(small_data["mass"]),
                light_speed=float(small_data["light_speed"]),
                external_density_scale=(
                    None
                    if small_data["external_density_scale"] is None
                    else float(small_data["external_density_scale"])
                ),
                k_operator=str(small_data["k_operator"]),
            )
            record = cls(
                schema_version=int(data["schema_version"]),
                run_id=str(data["run_id"]),
                light_speed=float(data["light_speed"]),
                mass=float(data["mass"]),
                mass_convention=str(data["mass_convention"]),
                small_basis=small_basis,
                geometry_bohr=cast(
                    tuple[tuple[float, float, float], ...],
                    tuple(
                        tuple(float(value) for value in row)
                        for row in data["geometry_bohr"]
                    ),
                ),
                atomic_numbers=tuple(
                    int(value) for value in data["atomic_numbers"]
                ),
                charge=int(data["charge"]),
                spin=int(data["spin"]),
                nelectron=int(data["nelectron"]),
                basis_label=str(data["basis_label"]),
                basis_identity=str(data["basis_identity"]),
                occupations=tuple(
                    float(value) for value in data["occupations"]
                ),
                scf_method=str(data["scf_method"]),
                scf_converged=bool(data["scf_converged"]),
                scf_conv_tol=float(data["scf_conv_tol"]),
                scf_max_cycle=int(data["scf_max_cycle"]),
                total_energy=float(data["total_energy"]),
                orbital_energies=tuple(
                    float(value) for value in data["orbital_energies"]
                ),
                source_checksum=str(data["source_checksum"]),
                package_version=str(data["package_version"]),
                pyscf_version=str(data["pyscf_version"]),
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProvenanceIntegrityError(
                "wave-function provenance JSON is invalid"
            ) from exc
        if record.schema_version != SCHEMA_VERSION:
            raise ProvenanceIntegrityError(
                f"unsupported provenance schema {record.schema_version}"
            )
        return record


@dataclass(slots=True, frozen=True)
class FieldArtifact:
    """Verified NPZ payload with its source wave-function identity."""

    arrays: dict[str, np.ndarray]
    record: WavefunctionRecord
    artifact_checksum: str


def _package_version() -> str:
    try:
        return version("paim4c")
    except PackageNotFoundError:
        return "0.1.0"


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    return repr(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        default=_json_default,
        sort_keys=True,
        separators=(",", ":"),
    )


def basis_identity(mol) -> tuple[str, str]:
    """Return a readable basis label and hash of the expanded basis."""
    label = _canonical_json(mol.basis)
    expanded = _canonical_json(mol._basis)
    return label, sha256(expanded.encode("utf-8")).hexdigest()


def _update_array(digest, name: str, values: np.ndarray) -> None:
    array = np.asarray(values)
    if array.dtype.hasobject:
        raise ProvenanceIntegrityError(f"{name} has object dtype")
    normalized_dtype = array.dtype.newbyteorder("<")
    normalized = np.ascontiguousarray(
        array.astype(normalized_dtype, copy=False)
    )
    digest.update(name.encode("utf-8"))
    digest.update(normalized.dtype.str.encode("ascii"))
    digest.update(_canonical_json(normalized.shape).encode("ascii"))
    digest.update(normalized.tobytes(order="C"))


def _source_checksum(
    mf,
    *,
    light_speed: float,
    mass: float,
    mass_convention: str,
    small_basis: raw_fields.SmallBasisMetadata,
    geometry_bohr: tuple[tuple[float, float, float], ...],
    atomic_numbers: tuple[int, ...],
    basis_identifier: str,
    scf_method: str,
    scf_conv_tol: float,
    scf_max_cycle: int,
) -> str:
    identity = {
        "light_speed_hex": float(light_speed).hex(),
        "mass_hex": float(mass).hex(),
        "mass_convention": mass_convention,
        "small_basis": {
            "convention": small_basis.convention.value,
            "mass_hex": float(small_basis.mass).hex(),
            "light_speed_hex": float(small_basis.light_speed).hex(),
            "external_density_scale_hex": (
                None
                if small_basis.external_density_scale is None
                else float(small_basis.external_density_scale).hex()
            ),
            "k_operator": small_basis.k_operator,
        },
        "geometry_bohr_hex": [
            [float(value).hex() for value in row] for row in geometry_bohr
        ],
        "atomic_numbers": atomic_numbers,
        "charge": int(mf.mol.charge),
        "spin": int(mf.mol.spin),
        "nelectron": int(mf.mol.nelectron),
        "basis_identity": basis_identifier,
        "scf_method": scf_method,
        "scf_conv_tol_hex": float(scf_conv_tol).hex(),
        "scf_max_cycle": int(scf_max_cycle),
    }
    digest = sha256(_canonical_json(identity).encode("utf-8"))
    _update_array(digest, "mo_coeff", mf.mo_coeff)
    _update_array(digest, "mo_occ", mf.mo_occ)
    _update_array(digest, "mo_energy", mf.mo_energy)
    _update_array(digest, "e_tot", np.asarray([mf.e_tot], dtype=float))
    return digest.hexdigest()


def create_wavefunction_record(
    mf,
    *,
    light_speed: float,
    mass: float = 1.0,
) -> WavefunctionRecord:
    """Create the authoritative record for a converged PySCF DHF object."""
    if not mf.converged:
        raise ProvenanceIntegrityError(
            "cannot record an unconverged wave function"
        )
    source_basis = raw_fields.small_basis_metadata(
        raw_fields.SmallBasisConvention.UNSCALED_DERIVATIVE,
        mass=mass,
        light_speed=light_speed,
    )
    geometry = cast(
        tuple[tuple[float, float, float], ...],
        tuple(
            tuple(float(value) for value in row)
            for row in mf.mol.atom_coords()
        ),
    )
    atomic_numbers = tuple(int(value) for value in mf.mol.atom_charges())
    basis_label, basis_identifier = basis_identity(mf.mol)
    method = f"{type(mf).__module__}.{type(mf).__qualname__}"
    checksum = _source_checksum(
        mf,
        light_speed=light_speed,
        mass=mass,
        mass_convention=MASS_CONVENTION,
        small_basis=source_basis,
        geometry_bohr=geometry,
        atomic_numbers=atomic_numbers,
        basis_identifier=basis_identifier,
        scf_method=method,
        scf_conv_tol=mf.conv_tol,
        scf_max_cycle=mf.max_cycle,
    )
    return WavefunctionRecord(
        schema_version=SCHEMA_VERSION,
        run_id=str(uuid4()),
        light_speed=float(light_speed),
        mass=float(mass),
        mass_convention=MASS_CONVENTION,
        small_basis=source_basis,
        geometry_bohr=geometry,
        atomic_numbers=atomic_numbers,
        charge=int(mf.mol.charge),
        spin=int(mf.mol.spin),
        nelectron=int(mf.mol.nelectron),
        basis_label=basis_label,
        basis_identity=basis_identifier,
        occupations=tuple(float(value) for value in mf.mo_occ),
        scf_method=method,
        scf_converged=bool(mf.converged),
        scf_conv_tol=float(mf.conv_tol),
        scf_max_cycle=int(mf.max_cycle),
        total_energy=float(mf.e_tot),
        orbital_energies=tuple(float(value) for value in mf.mo_energy),
        source_checksum=checksum,
        package_version=_package_version(),
        pyscf_version=str(PYSCF_VERSION),
    )


def verify_wavefunction_record(mf, record: WavefunctionRecord) -> None:
    """Verify a record against molecule identity and loaded SCF arrays."""
    if record.schema_version != SCHEMA_VERSION:
        raise ProvenanceIntegrityError("unsupported provenance schema")
    if record.mass_convention != MASS_CONVENTION:
        raise ProvenanceIntegrityError("unknown mass convention")
    if record.small_basis.mass != record.mass:
        raise ProvenanceIntegrityError("small-basis mass is inconsistent")
    if record.small_basis.light_speed != record.light_speed:
        raise ProvenanceIntegrityError(
            "small-basis light speed is inconsistent"
        )
    if (
        record.small_basis.convention
        is not raw_fields.SmallBasisConvention.UNSCALED_DERIVATIVE
    ):
        raise ProvenanceIntegrityError(
            "PySCF source basis must be recorded as unscaled_derivative"
        )
    try:
        validated_small_basis = raw_fields.small_basis_metadata(
            record.small_basis.convention,
            mass=record.mass,
            light_speed=record.light_speed,
            external_small_scale=record.small_basis.external_density_scale,
        )
    except ValueError as exc:
        raise ProvenanceIntegrityError(
            "small-basis density scale is invalid"
        ) from exc
    if validated_small_basis != record.small_basis:
        raise ProvenanceIntegrityError("small-basis metadata changed")
    geometry = np.asarray(record.geometry_bohr)
    if not np.array_equal(geometry, mf.mol.atom_coords()):
        raise ProvenanceIntegrityError("geometry does not match checkpoint")
    if not np.array_equal(record.atomic_numbers, mf.mol.atom_charges()):
        raise ProvenanceIntegrityError(
            "atomic numbers do not match checkpoint"
        )
    _, identifier = basis_identity(mf.mol)
    if identifier != record.basis_identity:
        raise ProvenanceIntegrityError("basis identity does not match")
    if record.charge != mf.mol.charge or record.spin != mf.mol.spin:
        raise ProvenanceIntegrityError("charge or spin does not match")
    if record.nelectron != mf.mol.nelectron:
        raise ProvenanceIntegrityError("electron count does not match")
    actual_method = f"{type(mf).__module__}.{type(mf).__qualname__}"
    if record.scf_method != actual_method:
        raise ProvenanceIntegrityError("SCF method does not match")
    if record.scf_converged != bool(mf.converged):
        raise ProvenanceIntegrityError("SCF convergence state does not match")
    if not np.array_equal(record.occupations, mf.mo_occ):
        raise ProvenanceIntegrityError("occupations do not match")
    if not np.array_equal(record.orbital_energies, mf.mo_energy):
        raise ProvenanceIntegrityError("orbital energies do not match")
    if record.total_energy != float(mf.e_tot):
        raise ProvenanceIntegrityError("total energy does not match")
    expected = _source_checksum(
        mf,
        light_speed=record.light_speed,
        mass=record.mass,
        mass_convention=record.mass_convention,
        small_basis=record.small_basis,
        geometry_bohr=record.geometry_bohr,
        atomic_numbers=record.atomic_numbers,
        basis_identifier=record.basis_identity,
        scf_method=record.scf_method,
        scf_conv_tol=record.scf_conv_tol,
        scf_max_cycle=record.scf_max_cycle,
    )
    if expected != record.source_checksum:
        raise ProvenanceIntegrityError(
            "source wave-function checksum does not match"
        )


def attach_wavefunction_record(mf, record: WavefunctionRecord):
    """Verify and attach the authoritative record to a PySCF object."""
    verify_wavefunction_record(mf, record)
    mf._paim4c_provenance = record
    mf._paim4c_light_speed = record.light_speed
    return mf


def get_wavefunction_record(mf) -> WavefunctionRecord:
    """Return an attached record or reject an untracked wave function."""
    record = getattr(mf, "_paim4c_provenance", None)
    if not isinstance(record, WavefunctionRecord):
        raise MissingProvenanceError(
            "wave function has no typed paim4c provenance record"
        )
    legacy_c = getattr(mf, "_paim4c_light_speed", record.light_speed)
    if float(legacy_c) != record.light_speed:
        raise ProvenanceIntegrityError(
            "legacy light-speed stamp conflicts with typed record"
        )
    return record


def resolve_evaluation_constants(
    mf,
    *,
    light_speed: float | None,
    mass: float | None,
) -> tuple[float, float, WavefunctionRecord]:
    """Resolve absent constants from the record and reject every conflict."""
    record = get_wavefunction_record(mf)
    if light_speed is not None and float(light_speed) != record.light_speed:
        raise ProvenanceConflictError(
            "explicit light_speed conflicts with wave-function provenance: "
            f"{float(light_speed)!r} != {record.light_speed!r}"
        )
    if mass is not None and float(mass) != record.mass:
        raise ProvenanceConflictError(
            "explicit mass conflicts with wave-function provenance: "
            f"{float(mass)!r} != {record.mass!r}"
        )
    return record.light_speed, record.mass, record


def _record_checksum(serialized: str) -> str:
    return sha256(serialized.encode("utf-8")).hexdigest()


def write_checkpoint_record(
    checkpoint: str | Path, record: WavefunctionRecord
) -> None:
    """Persist the typed record and its independent JSON checksum."""
    path = str(checkpoint)
    serialized = record.to_json()
    lib.chkfile.dump(path, RECORD_JSON_KEY, np.bytes_(serialized))
    lib.chkfile.dump(
        path,
        RECORD_CHECKSUM_KEY,
        np.bytes_(_record_checksum(serialized)),
    )


def _decode_text(value: Any, *, name: str) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray) and value.shape == ():
        return _decode_text(value.item(), name=name)
    raise ProvenanceIntegrityError(f"{name} is not encoded text")


def read_checkpoint_record(checkpoint: str | Path) -> WavefunctionRecord:
    """Read and checksum-verify a checkpoint provenance record."""
    path = Path(checkpoint)
    if not path.is_file():
        raise MissingProvenanceError(f"checkpoint does not exist: {path}")
    serialized_value = lib.chkfile.load(str(path), RECORD_JSON_KEY)
    checksum_value = lib.chkfile.load(str(path), RECORD_CHECKSUM_KEY)
    if serialized_value is None or checksum_value is None:
        raise MissingProvenanceError(
            "checkpoint has no paim4c provenance; legacy checkpoints must "
            "be explicitly regenerated"
        )
    serialized = _decode_text(serialized_value, name="record JSON")
    checksum = _decode_text(checksum_value, name="record checksum")
    if _record_checksum(serialized) != checksum:
        raise ProvenanceIntegrityError(
            "checkpoint provenance checksum does not match"
        )
    return WavefunctionRecord.from_json(serialized)


def save_dhf_checkpoint(mf, checkpoint: str | Path) -> WavefunctionRecord:
    """Write standard PySCF arrays plus verified paim4c provenance."""
    record = get_wavefunction_record(mf)
    verify_wavefunction_record(mf, record)
    path = Path(checkpoint)
    mf.chkfile = str(path)
    mf.dump_chk(str(path))
    write_checkpoint_record(path, record)
    if read_checkpoint_record(path) != record:
        raise ProvenanceIntegrityError(
            "checkpoint record changed during persistence"
        )
    return record


def load_dhf_checkpoint(
    mol,
    checkpoint: str | Path,
    *,
    expected_light_speed: float | None = None,
):
    """Restore a DHF object only after provenance and source verification."""
    path = Path(checkpoint)
    record = read_checkpoint_record(path)
    if (
        expected_light_speed is not None
        and float(expected_light_speed) != record.light_speed
    ):
        raise ProvenanceConflictError(
            "requested checkpoint light_speed conflicts with persisted "
            f"record: {float(expected_light_speed)!r} != "
            f"{record.light_speed!r}"
        )
    data = lib.chkfile.load(str(path), "scf")
    required = {"mo_coeff", "mo_energy", "mo_occ", "e_tot"}
    if not isinstance(data, dict) or not required.issubset(data):
        raise ProvenanceIntegrityError("checkpoint SCF data are incomplete")
    mf = scf.DHF(mol)
    mf.mo_coeff = np.asarray(data["mo_coeff"])
    mf.mo_energy = np.asarray(data["mo_energy"])
    mf.mo_occ = np.asarray(data["mo_occ"])
    mf.e_tot = float(data["e_tot"])
    mf.converged = record.scf_converged
    mf.conv_tol = record.scf_conv_tol
    mf.max_cycle = record.scf_max_cycle
    mf.chkfile = str(path)
    return attach_wavefunction_record(mf, record)


def _artifact_digest(
    serialized_record: str, arrays: dict[str, np.ndarray]
) -> str:
    digest = sha256(serialized_record.encode("utf-8"))
    for name in sorted(arrays):
        _update_array(digest, name, arrays[name])
    return digest.hexdigest()


def save_field_npz(
    path: str | Path,
    record: WavefunctionRecord,
    **arrays: np.ndarray,
) -> str:
    """Persist field arrays with full source provenance and checksums."""
    if not arrays:
        raise ValueError("at least one field artifact array is required")
    if any(name.startswith(ARTIFACT_PREFIX) for name in arrays):
        raise ValueError("artifact array name uses the reserved prefix")
    normalized = {name: np.asarray(value) for name, value in arrays.items()}
    for name, values in normalized.items():
        if np.issubdtype(values.dtype, np.number) and not np.all(
            np.isfinite(values)
        ):
            raise ValueError(
                f"artifact array {name!r} contains NaN or infinity"
            )
    serialized = record.to_json()
    artifact_checksum = _artifact_digest(serialized, normalized)
    np.savez_compressed(
        path,
        **normalized,
        **{
            ARTIFACT_RECORD_JSON: np.asarray(serialized),
            ARTIFACT_RECORD_CHECKSUM: np.asarray(_record_checksum(serialized)),
            ARTIFACT_SOURCE_CHECKSUM: np.asarray(record.source_checksum),
            ARTIFACT_CHECKSUM: np.asarray(artifact_checksum),
        },
    )
    return artifact_checksum


def load_field_npz(
    path: str | Path,
    *,
    expected_record: WavefunctionRecord | None = None,
) -> FieldArtifact:
    """Load an NPZ artifact only after record and payload verification."""
    with np.load(path, allow_pickle=False) as archive:
        required = {
            ARTIFACT_RECORD_JSON,
            ARTIFACT_RECORD_CHECKSUM,
            ARTIFACT_SOURCE_CHECKSUM,
            ARTIFACT_CHECKSUM,
        }
        if not required.issubset(archive.files):
            raise MissingProvenanceError(
                "field NPZ has no complete paim4c provenance; legacy "
                "artifacts must be explicitly regenerated"
            )
        serialized = _decode_text(
            archive[ARTIFACT_RECORD_JSON], name="artifact record JSON"
        )
        record_checksum = _decode_text(
            archive[ARTIFACT_RECORD_CHECKSUM],
            name="artifact record checksum",
        )
        source_checksum = _decode_text(
            archive[ARTIFACT_SOURCE_CHECKSUM],
            name="artifact source checksum",
        )
        artifact_checksum = _decode_text(
            archive[ARTIFACT_CHECKSUM], name="artifact checksum"
        )
        arrays = {
            name: np.array(archive[name], copy=True)
            for name in archive.files
            if not name.startswith(ARTIFACT_PREFIX)
        }
    if _record_checksum(serialized) != record_checksum:
        raise ProvenanceIntegrityError(
            "field artifact record checksum does not match"
        )
    record = WavefunctionRecord.from_json(serialized)
    if source_checksum != record.source_checksum:
        raise ProvenanceIntegrityError(
            "field artifact source checksum does not match its record"
        )
    expected_artifact = _artifact_digest(serialized, arrays)
    if artifact_checksum != expected_artifact:
        raise ProvenanceIntegrityError(
            "field artifact payload checksum does not match"
        )
    if expected_record is not None and record != expected_record:
        raise ProvenanceConflictError(
            "field artifact record conflicts with expected wave function"
        )
    return FieldArtifact(
        arrays=arrays,
        record=record,
        artifact_checksum=artifact_checksum,
    )


__all__ = [
    "ARTIFACT_CHECKSUM",
    "ARTIFACT_RECORD_CHECKSUM",
    "ARTIFACT_RECORD_JSON",
    "ARTIFACT_SOURCE_CHECKSUM",
    "FieldArtifact",
    "MASS_CONVENTION",
    "MissingProvenanceError",
    "ProvenanceConflictError",
    "ProvenanceError",
    "ProvenanceIntegrityError",
    "RECORD_CHECKSUM_KEY",
    "RECORD_JSON_KEY",
    "SCHEMA_VERSION",
    "WavefunctionRecord",
    "attach_wavefunction_record",
    "basis_identity",
    "create_wavefunction_record",
    "get_wavefunction_record",
    "load_dhf_checkpoint",
    "load_field_npz",
    "read_checkpoint_record",
    "resolve_evaluation_constants",
    "save_dhf_checkpoint",
    "save_field_npz",
    "verify_wavefunction_record",
    "write_checkpoint_record",
]
