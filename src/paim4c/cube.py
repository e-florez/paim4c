"""Archival Gaussian-cube I/O with verified scientific manifests.

The cube text keeps the conventional Gaussian header order and free-format,
whitespace-separated scalar values used by MultiWFN.  ``CubeGrid`` is
axis-aligned, so readers explicitly reject non-axis-aligned cube axes rather
than silently dropping off-diagonal components.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterator, cast

import numpy as np

from paim4c.grid import CubeGrid
from paim4c.provenance import (
    MASS_CONVENTION,
    ProvenanceConflictError,
    ProvenanceIntegrityError,
    WavefunctionRecord,
)
from paim4c.raw_fields import (
    SmallBasisConvention,
    SmallBasisMetadata,
    small_basis_metadata,
)


MANIFEST_SCHEMA_VERSION = 1
MANIFEST_SUFFIX = ".manifest.json"
DEFAULT_MANTISSA_DIGITS = 15
MIN_MANTISSA_DIGITS = 11
MAX_MANTISSA_DIGITS = 15
HEADER_MIXED_TOLERANCE = 5e-15
DENSITY_NEGATIVE_TOLERANCE = 5e-13
DENSITY_FIELDS = frozenset({"rho_dirac", "rho_schrodinger"})


class CubeError(ValueError):
    """Base class for invalid, incomplete, or inconsistent cube artifacts."""


class MissingCubeManifestError(CubeError):
    """The mandatory companion manifest is absent."""


class CubeFormatError(CubeError):
    """The cube text is malformed or outside paim4c's supported subset."""


class CubeIntegrityError(CubeError):
    """Cube bytes, manifest content, or scientific metadata are inconsistent."""


@dataclass(slots=True, frozen=True)
class CubeManifest:
    """Typed, versioned scientific identity of a scalar cube artifact."""

    schema_version: int
    field_name: str
    units: str
    light_speed: float
    mass: float
    mass_convention: str
    small_basis: SmallBasisMetadata
    geometry_bohr: tuple[tuple[float, float, float], ...]
    atomic_numbers: tuple[int, ...]
    origin_bohr: tuple[float, float, float]
    axes_bohr: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    dimensions: tuple[int, int, int]
    occupations_reference: str
    code_revision: str
    source_wavefunction_checksum: str
    wavefunction_record_checksum: str
    wavefunction_record: WavefunctionRecord
    cube_checksum: str
    manifest_checksum: str

    def payload_dict(self) -> dict[str, Any]:
        """Return the manifest content covered by ``manifest_checksum``."""
        return {
            "schema_version": self.schema_version,
            "field_name": self.field_name,
            "units": self.units,
            "light_speed": self.light_speed,
            "mass": self.mass,
            "mass_convention": self.mass_convention,
            "small_basis": _small_basis_dict(self.small_basis),
            "geometry_bohr": [list(row) for row in self.geometry_bohr],
            "atomic_numbers": list(self.atomic_numbers),
            "origin_bohr": list(self.origin_bohr),
            "axes_bohr": [list(row) for row in self.axes_bohr],
            "dimensions": list(self.dimensions),
            "occupations_reference": self.occupations_reference,
            "code_revision": self.code_revision,
            "source_wavefunction_checksum": (
                self.source_wavefunction_checksum
            ),
            "wavefunction_record_checksum": (
                self.wavefunction_record_checksum
            ),
            "wavefunction_record": self.wavefunction_record.to_dict(),
            "cube_checksum": self.cube_checksum,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the complete JSON representation."""
        return {
            "payload": self.payload_dict(),
            "manifest_checksum": self.manifest_checksum,
        }

    def to_json(self) -> str:
        """Serialize deterministically as UTF-8 JSON."""
        return _canonical_json(self.to_dict()) + "\n"


@dataclass(slots=True, frozen=True)
class CubeArtifact:
    """A cube returned only after byte, manifest, and field validation."""

    grid: CubeGrid
    values: np.ndarray
    charges: np.ndarray
    coords: np.ndarray
    manifest: CubeManifest

    def __iter__(self) -> Iterator[np.ndarray | CubeGrid]:
        """Preserve the former four-value unpacking surface."""
        yield self.grid
        yield self.values
        yield self.charges
        yield self.coords


def manifest_path(path: str | Path) -> Path:
    """Return the mandatory sidecar path for a cube."""
    cube_path = Path(path)
    return cube_path.with_suffix(cube_path.suffix + MANIFEST_SUFFIX)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _text_checksum(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _record_checksum(record: WavefunctionRecord) -> str:
    return _text_checksum(record.to_json())


def _cube_checksum(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_tree_revision() -> str:
    """Hash the installed paim4c Python sources without requiring git."""
    digest = sha256(b"paim4c-source-tree-v1\0")
    source_dir = Path(__file__).resolve().parent
    for path in sorted(source_dir.glob("*.py"), key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def _small_basis_dict(metadata: SmallBasisMetadata) -> dict[str, Any]:
    return {
        "convention": metadata.convention.value,
        "mass": metadata.mass,
        "light_speed": metadata.light_speed,
        "external_density_scale": metadata.external_density_scale,
        "k_operator": metadata.k_operator,
    }


def _validate_field_identity(field_name: Any, units: Any) -> None:
    if not isinstance(field_name, str) or not isinstance(units, str):
        raise CubeFormatError("field_name and units must be strings")
    if not field_name or not units:
        raise CubeFormatError("field_name and units must be nonempty")
    if any(character in field_name + units for character in "\r\n"):
        raise CubeFormatError(
            "field_name and units must fit on one header line"
        )
    if " units=" in field_name:
        raise CubeFormatError(
            "field_name contains the reserved units delimiter"
        )


def _small_basis_from_dict(data: Any) -> SmallBasisMetadata:
    if not isinstance(data, dict):
        raise CubeIntegrityError("manifest small_basis is not an object")
    required = {
        "convention",
        "mass",
        "light_speed",
        "external_density_scale",
        "k_operator",
    }
    if set(data) != required:
        raise CubeIntegrityError("manifest small_basis keys are invalid")
    if not isinstance(data["convention"], str) or not isinstance(
        data["k_operator"], str
    ):
        raise CubeIntegrityError(
            "manifest small_basis text fields are invalid"
        )
    for name in ("mass", "light_speed"):
        if isinstance(data[name], bool) or not isinstance(
            data[name], (int, float)
        ):
            raise CubeIntegrityError(
                f"manifest small_basis {name} is not numeric"
            )
    external = data["external_density_scale"]
    if external is not None and (
        isinstance(external, bool) or not isinstance(external, (int, float))
    ):
        raise CubeIntegrityError(
            "manifest small_basis external_density_scale is not numeric"
        )
    try:
        return SmallBasisMetadata(
            convention=SmallBasisConvention(data["convention"]),
            mass=float(data["mass"]),
            light_speed=float(data["light_speed"]),
            external_density_scale=(
                None
                if data["external_density_scale"] is None
                else float(data["external_density_scale"])
            ),
            k_operator=str(data["k_operator"]),
        )
    except (TypeError, ValueError) as exc:
        raise CubeIntegrityError("manifest small_basis is invalid") from exc


def _validate_small_basis(
    metadata: SmallBasisMetadata,
    record: WavefunctionRecord,
    *,
    source: bool = False,
) -> None:
    if (
        metadata.mass != record.mass
        or metadata.light_speed != record.light_speed
    ):
        label = "source" if source else "evaluation"
        raise CubeIntegrityError(
            f"{label} small-basis constants conflict with wave-function record"
        )
    try:
        canonical = small_basis_metadata(
            metadata.convention,
            mass=metadata.mass,
            light_speed=metadata.light_speed,
            external_small_scale=metadata.external_density_scale,
        )
    except ValueError as exc:
        raise CubeIntegrityError(
            "small-basis density scale is invalid"
        ) from exc
    if canonical != metadata:
        raise CubeIntegrityError("small-basis metadata is noncanonical")
    if (
        source
        and metadata.convention is not SmallBasisConvention.UNSCALED_DERIVATIVE
    ):
        raise CubeIntegrityError(
            "PySCF wave-function source basis must be unscaled_derivative"
        )


def _axes_for_grid(grid: CubeGrid) -> np.ndarray:
    return np.diag(np.asarray(grid.step, dtype=float))


def _mixed_close(left: np.ndarray, right: np.ndarray) -> bool:
    scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
    return bool(np.all(np.abs(left - right) <= HEADER_MIXED_TOLERANCE * scale))


def _validate_grid(grid: CubeGrid) -> tuple[np.ndarray, np.ndarray]:
    origin = np.asarray(grid.origin, dtype=float)
    step = np.asarray(grid.step, dtype=float)
    if origin.shape != (3,) or step.shape != (3,):
        raise CubeFormatError("cube origin and step must have shape (3,)")
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(step)):
        raise CubeFormatError("cube origin and step must be finite")
    if np.any(step <= 0.0):
        raise CubeFormatError("cube step lengths must be positive")
    if len(grid.shape) != 3 or any(
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
        for value in grid.shape
    ):
        raise CubeFormatError(
            "cube dimensions must be three positive integers"
        )
    return origin, step


def _validate_values(
    values: np.ndarray,
    *,
    npts: int,
    field_name: str,
) -> np.ndarray:
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.complexfloating):
        raise CubeFormatError("cube scalar values must be explicitly real")
    try:
        flat = np.asarray(array, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise CubeFormatError("cube values must be real numeric data") from exc
    if flat.size != npts:
        raise CubeFormatError(
            f"cube value count is {flat.size}; expected exactly {npts}"
        )
    if not np.all(np.isfinite(flat)):
        raise CubeFormatError("cube values contain NaN or infinity")
    if field_name in DENSITY_FIELDS:
        lower_bounds = -DENSITY_NEGATIVE_TOLERANCE * np.maximum(
            1.0, np.abs(flat)
        )
        invalid = flat < lower_bounds
        if np.any(invalid):
            first = int(np.flatnonzero(invalid)[0])
            raise CubeFormatError(
                f"{field_name} violates pointwise positivity at index {first}: "
                f"{flat[first]!r} is below {lower_bounds[first]!r}"
            )
    return flat


def _validate_geometry(
    record: WavefunctionRecord,
    charges: np.ndarray,
    coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    charge_array = np.asarray(charges)
    coord_array = np.asarray(coords, dtype=float)
    expected_charges = np.asarray(record.atomic_numbers, dtype=int)
    expected_coords = np.asarray(record.geometry_bohr, dtype=float)
    if charge_array.shape != expected_charges.shape:
        raise ProvenanceConflictError(
            "cube atomic-number shape conflicts with wave-function record"
        )
    if not np.array_equal(charge_array, expected_charges):
        raise ProvenanceConflictError(
            "cube atomic numbers conflict with wave-function record"
        )
    if coord_array.shape != expected_coords.shape:
        raise ProvenanceConflictError(
            "cube geometry shape conflicts with wave-function record"
        )
    if not np.all(np.isfinite(coord_array)):
        raise CubeFormatError("cube atomic coordinates must be finite")
    if not np.array_equal(coord_array, expected_coords):
        raise ProvenanceConflictError(
            "cube geometry conflicts with wave-function record"
        )
    return expected_charges, expected_coords


def _parse_three_floats(
    value: Any, *, name: str
) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise CubeIntegrityError(f"manifest {name} must contain three values")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float))
        for item in value
    ):
        raise CubeIntegrityError(f"manifest {name} is not numeric")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise CubeIntegrityError(f"manifest {name} is not numeric") from exc
    if not np.all(np.isfinite(result)):
        raise CubeIntegrityError(f"manifest {name} must be finite")
    return result  # type: ignore[return-value]


def _parse_manifest(path: Path) -> CubeManifest:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise MissingCubeManifestError(
            f"cube manifest does not exist: {path}"
        ) from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CubeIntegrityError(
            "cube manifest is not valid UTF-8 JSON"
        ) from exc
    if not isinstance(document, dict) or set(document) != {
        "payload",
        "manifest_checksum",
    }:
        raise CubeIntegrityError("cube manifest envelope is invalid")
    payload = document["payload"]
    if not isinstance(payload, dict):
        raise CubeIntegrityError("cube manifest payload is not an object")
    expected_keys = {
        "schema_version",
        "field_name",
        "units",
        "light_speed",
        "mass",
        "mass_convention",
        "small_basis",
        "geometry_bohr",
        "atomic_numbers",
        "origin_bohr",
        "axes_bohr",
        "dimensions",
        "occupations_reference",
        "code_revision",
        "source_wavefunction_checksum",
        "wavefunction_record_checksum",
        "wavefunction_record",
        "cube_checksum",
    }
    if set(payload) != expected_keys:
        raise CubeIntegrityError("cube manifest payload keys are invalid")
    manifest_checksum = document["manifest_checksum"]
    if (
        not isinstance(manifest_checksum, str)
        or _text_checksum(_canonical_json(payload)) != manifest_checksum
    ):
        raise CubeIntegrityError("cube manifest checksum does not match")
    try:
        if isinstance(payload["schema_version"], bool) or not isinstance(
            payload["schema_version"], int
        ):
            raise CubeIntegrityError(
                "manifest schema_version is not an integer"
            )
        schema_version = payload["schema_version"]
        if schema_version != MANIFEST_SCHEMA_VERSION:
            raise CubeIntegrityError(
                f"unsupported cube manifest schema {schema_version}"
            )
        text_fields = {
            "field_name",
            "units",
            "mass_convention",
            "occupations_reference",
            "code_revision",
            "source_wavefunction_checksum",
            "wavefunction_record_checksum",
            "cube_checksum",
        }
        if any(not isinstance(payload[name], str) for name in text_fields):
            raise CubeIntegrityError("manifest text field has an invalid type")
        for name in ("light_speed", "mass"):
            if isinstance(payload[name], bool) or not isinstance(
                payload[name], (int, float)
            ):
                raise CubeIntegrityError(f"manifest {name} is not numeric")
        field_name = payload["field_name"]
        units = payload["units"]
        light_speed = float(payload["light_speed"])
        mass = float(payload["mass"])
        mass_convention = payload["mass_convention"]
        small_basis = _small_basis_from_dict(payload["small_basis"])
        geometry_data = payload["geometry_bohr"]
        if not isinstance(geometry_data, list):
            raise CubeIntegrityError("manifest geometry_bohr is invalid")
        geometry = tuple(
            _parse_three_floats(row, name="geometry row")
            for row in geometry_data
        )
        atomic_data = payload["atomic_numbers"]
        if not isinstance(atomic_data, list):
            raise CubeIntegrityError("manifest atomic_numbers is invalid")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in atomic_data
        ):
            raise CubeIntegrityError(
                "manifest atomic_numbers must be integers"
            )
        atomic_numbers = tuple(atomic_data)
        origin = _parse_three_floats(
            payload["origin_bohr"], name="origin_bohr"
        )
        axes_data = payload["axes_bohr"]
        if not isinstance(axes_data, list) or len(axes_data) != 3:
            raise CubeIntegrityError("manifest axes_bohr is invalid")
        axes = cast(
            tuple[
                tuple[float, float, float],
                tuple[float, float, float],
                tuple[float, float, float],
            ],
            tuple(
                _parse_three_floats(row, name="axis vector")
                for row in axes_data
            ),
        )
        dimension_data = payload["dimensions"]
        if not isinstance(dimension_data, list) or len(dimension_data) != 3:
            raise CubeIntegrityError("manifest dimensions are invalid")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in dimension_data
        ):
            raise CubeIntegrityError("manifest dimensions must be integers")
        dimensions = cast(tuple[int, int, int], tuple(dimension_data))
        occupations_reference = payload["occupations_reference"]
        code_revision = payload["code_revision"]
        source_checksum = payload["source_wavefunction_checksum"]
        record_checksum = payload["wavefunction_record_checksum"]
        cube_checksum = payload["cube_checksum"]
        record_serialized = _canonical_json(payload["wavefunction_record"])
        record = WavefunctionRecord.from_json(record_serialized)
    except (TypeError, ValueError, KeyError) as exc:
        if isinstance(exc, (CubeIntegrityError, ProvenanceIntegrityError)):
            raise
        raise CubeIntegrityError("cube manifest fields are invalid") from exc
    for name, scalar in {"light_speed": light_speed, "mass": mass}.items():
        if not np.isfinite(scalar) or scalar <= 0.0:
            raise CubeIntegrityError(
                f"manifest {name} must be positive and finite"
            )
    try:
        _validate_field_identity(field_name, units)
    except CubeFormatError as exc:
        raise CubeIntegrityError("manifest field identity is invalid") from exc
    if any(value <= 0 for value in dimensions):
        raise CubeIntegrityError("manifest dimensions must be positive")
    if len(atomic_numbers) != len(geometry):
        raise CubeIntegrityError(
            "manifest geometry and atoms differ in length"
        )
    if not code_revision.startswith("sha256:") or len(code_revision) != 71:
        raise CubeIntegrityError("manifest code_revision is invalid")
    checksum_fields = {
        "source wave-function": source_checksum,
        "wave-function record": record_checksum,
        "cube": cube_checksum,
        "manifest": manifest_checksum,
    }
    if any(
        len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
        for value in checksum_fields.values()
    ):
        raise CubeIntegrityError(
            "manifest contains an invalid SHA-256 checksum"
        )
    if record_checksum != _record_checksum(record):
        raise CubeIntegrityError(
            "embedded wave-function record checksum differs"
        )
    if source_checksum != record.source_checksum:
        raise CubeIntegrityError(
            "source checksum conflicts with embedded record"
        )
    if light_speed != record.light_speed or mass != record.mass:
        raise CubeIntegrityError("c or mass conflicts with embedded record")
    if mass_convention != record.mass_convention:
        raise CubeIntegrityError(
            "mass convention conflicts with embedded record"
        )
    if mass_convention != MASS_CONVENTION:
        raise CubeIntegrityError("mass convention is not supported")
    _validate_small_basis(record.small_basis, record, source=True)
    _validate_small_basis(small_basis, record)
    if (
        geometry != record.geometry_bohr
        or atomic_numbers != record.atomic_numbers
    ):
        raise CubeIntegrityError("geometry conflicts with embedded record")
    expected_occ_ref = f"wavefunction_record:{record_checksum}#occupations"
    if occupations_reference != expected_occ_ref:
        raise CubeIntegrityError("occupations reference is invalid")
    return CubeManifest(
        schema_version=schema_version,
        field_name=field_name,
        units=units,
        light_speed=light_speed,
        mass=mass,
        mass_convention=mass_convention,
        small_basis=small_basis,
        geometry_bohr=geometry,
        atomic_numbers=atomic_numbers,
        origin_bohr=origin,
        axes_bohr=axes,
        dimensions=dimensions,
        occupations_reference=occupations_reference,
        code_revision=code_revision,
        source_wavefunction_checksum=source_checksum,
        wavefunction_record_checksum=record_checksum,
        wavefunction_record=record,
        cube_checksum=cube_checksum,
        manifest_checksum=manifest_checksum,
    )


def _build_manifest(
    *,
    field_name: str,
    units: str,
    record: WavefunctionRecord,
    small_basis: SmallBasisMetadata,
    grid: CubeGrid,
    cube_checksum: str,
) -> CubeManifest:
    _validate_field_identity(field_name, units)
    origin, _ = _validate_grid(grid)
    axes = _axes_for_grid(grid)
    record_checksum = _record_checksum(record)
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "field_name": field_name,
        "units": units,
        "light_speed": record.light_speed,
        "mass": record.mass,
        "mass_convention": record.mass_convention,
        "small_basis": _small_basis_dict(small_basis),
        "geometry_bohr": [list(row) for row in record.geometry_bohr],
        "atomic_numbers": list(record.atomic_numbers),
        "origin_bohr": origin.tolist(),
        "axes_bohr": axes.tolist(),
        "dimensions": list(grid.shape),
        "occupations_reference": (
            f"wavefunction_record:{record_checksum}#occupations"
        ),
        "code_revision": _source_tree_revision(),
        "source_wavefunction_checksum": record.source_checksum,
        "wavefunction_record_checksum": record_checksum,
        "wavefunction_record": record.to_dict(),
        "cube_checksum": cube_checksum,
    }
    checksum = _text_checksum(_canonical_json(payload))
    return CubeManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        field_name=field_name,
        units=units,
        light_speed=record.light_speed,
        mass=record.mass,
        mass_convention=record.mass_convention,
        small_basis=small_basis,
        geometry_bohr=record.geometry_bohr,
        atomic_numbers=record.atomic_numbers,
        origin_bohr=tuple(float(value) for value in origin),  # type: ignore[arg-type]
        axes_bohr=tuple(tuple(float(value) for value in row) for row in axes),  # type: ignore[arg-type]
        dimensions=grid.shape,
        occupations_reference=payload["occupations_reference"],
        code_revision=payload["code_revision"],
        source_wavefunction_checksum=record.source_checksum,
        wavefunction_record_checksum=record_checksum,
        wavefunction_record=record,
        cube_checksum=cube_checksum,
        manifest_checksum=checksum,
    )


def write_cube(
    path: str | Path,
    grid: CubeGrid,
    values: np.ndarray,
    charges: np.ndarray,
    coords: np.ndarray,
    *,
    field_name: str,
    record: WavefunctionRecord,
    small_basis: SmallBasisMetadata,
    units: str = "a0^-3",
    comment: str = "paim4c scalar field",
    digits: int = DEFAULT_MANTISSA_DIGITS,
) -> CubeManifest:
    """Write one archival cube and its mandatory verified manifest.

    ``digits`` counts digits after the decimal point in exponential notation;
    the supported range therefore emits 12--16 significant digits.  The
    default is 16 significant digits for both data and every header float.
    """
    cube_path = Path(path)
    _validate_field_identity(field_name, units)
    if not isinstance(record, WavefunctionRecord):
        raise TypeError("record must be a WavefunctionRecord")
    if not isinstance(small_basis, SmallBasisMetadata):
        raise TypeError("small_basis must be SmallBasisMetadata")
    if record.mass_convention != MASS_CONVENTION:
        raise CubeIntegrityError(
            "wave-function mass convention is unsupported"
        )
    if field_name == "rho_schrodinger":
        raise CubeFormatError(
            "rho_schrodinger archival output requires a typed NR source "
            "record; a DHF WavefunctionRecord must not be substituted"
        )
    _validate_small_basis(record.small_basis, record, source=True)
    _validate_small_basis(small_basis, record)
    if any(character in comment for character in "\r\n"):
        raise CubeFormatError("cube comment must fit on one header line")
    if (
        isinstance(digits, bool)
        or not isinstance(digits, (int, np.integer))
        or not MIN_MANTISSA_DIGITS <= int(digits) <= MAX_MANTISSA_DIGITS
    ):
        raise CubeFormatError(
            "digits must emit 12--16 significant digits (11--15 mantissa digits)"
        )
    origin, step = _validate_grid(grid)
    flat = _validate_values(values, npts=grid.npts, field_name=field_name)
    atomic_numbers, geometry = _validate_geometry(record, charges, coords)
    axes = np.diag(step)
    width = int(digits) + 8

    with cube_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{comment}\n")
        handle.write(f"paim4c field={field_name} units={units}\n")
        handle.write(
            f"{len(atomic_numbers):5d} "
            + " ".join(f"{value:{width}.{digits}E}" for value in origin)
            + "\n"
        )
        for count, axis in zip(grid.shape, axes):
            handle.write(
                f"{count:5d} "
                + " ".join(f"{value:{width}.{digits}E}" for value in axis)
                + "\n"
            )
        for atomic_number, coord in zip(atomic_numbers, geometry):
            handle.write(
                f"{int(atomic_number):5d} "
                f"{float(atomic_number):{width}.{digits}E} "
                + " ".join(f"{value:{width}.{digits}E}" for value in coord)
                + "\n"
            )
        rows = flat.reshape(grid.shape[0] * grid.shape[1], grid.shape[2])
        for row in rows:
            for start in range(0, grid.shape[2], 6):
                segment = row[start : start + 6]
                handle.write(
                    " ".join(f"{value:{width}.{digits}E}" for value in segment)
                    + "\n"
                )

    manifest = _build_manifest(
        field_name=field_name,
        units=units,
        record=record,
        small_basis=small_basis,
        grid=grid,
        cube_checksum=_cube_checksum(cube_path),
    )
    manifest_path(cube_path).write_text(manifest.to_json(), encoding="utf-8")
    return manifest


def _parse_count(token: str, *, name: str, allow_zero: bool = False) -> int:
    try:
        value = int(token)
    except ValueError as exc:
        raise CubeFormatError(f"cube {name} is not an integer") from exc
    if value < 0 or (value == 0 and not allow_zero):
        raise CubeFormatError(f"cube {name} must be positive")
    return value


def _parse_float_tokens(tokens: list[str], *, name: str) -> np.ndarray:
    try:
        values = np.asarray([float(token) for token in tokens], dtype=float)
    except ValueError as exc:
        raise CubeFormatError(f"cube {name} is not numeric") from exc
    if not np.all(np.isfinite(values)):
        raise CubeFormatError(f"cube {name} contains NaN or infinity")
    return values


def _read_cube_text(
    path: Path,
) -> tuple[
    CubeGrid,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    str,
    str,
]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise CubeFormatError(f"cube does not exist: {path}") from exc
    except (OSError, UnicodeError) as exc:
        raise CubeFormatError("cube is not valid UTF-8 text") from exc
    if len(lines) < 6:
        raise CubeFormatError("cube header is incomplete")
    structured_prefix = "paim4c field="
    if not lines[1].startswith(structured_prefix) or " units=" not in lines[1]:
        raise CubeFormatError("cube field/units header is invalid")
    header_field, header_units = lines[1][len(structured_prefix) :].split(
        " units=", 1
    )
    if not header_field or not header_units:
        raise CubeFormatError("cube field/units header is incomplete")
    atom_header = lines[2].split()
    if len(atom_header) != 4:
        raise CubeFormatError("cube atom/origin header must have four fields")
    natm = _parse_count(atom_header[0], name="atom count")
    origin = _parse_float_tokens(atom_header[1:], name="origin")
    dimensions: list[int] = []
    axes: list[np.ndarray] = []
    for axis_number, line in enumerate(lines[3:6]):
        tokens = line.split()
        if len(tokens) != 4:
            raise CubeFormatError("cube axis header must have four fields")
        dimensions.append(
            _parse_count(tokens[0], name=f"axis-{axis_number} dimension")
        )
        axes.append(_parse_float_tokens(tokens[1:], name="axis vector"))
    axes_array = np.asarray(axes)
    off_diagonal = axes_array - np.diag(np.diag(axes_array))
    if np.any(off_diagonal != 0.0):
        raise CubeFormatError(
            "non-axis-aligned cube axes are unsupported by CubeGrid"
        )
    step = np.diag(axes_array)
    if np.any(step <= 0.0):
        raise CubeFormatError("cube axis steps must be positive")
    atom_end = 6 + natm
    if len(lines) < atom_end:
        raise CubeFormatError("cube atom records are incomplete")
    charges = np.empty(natm, dtype=int)
    coords = np.empty((natm, 3), dtype=float)
    for index, line in enumerate(lines[6:atom_end]):
        tokens = line.split()
        if len(tokens) != 5:
            raise CubeFormatError("cube atom record must have five fields")
        charges[index] = _parse_count(
            tokens[0], name="atomic number", allow_zero=False
        )
        atom_values = _parse_float_tokens(tokens[1:], name="atom record")
        if atom_values[0] != float(charges[index]):
            raise CubeFormatError(
                "cube nuclear charge differs from its atomic number"
            )
        coords[index] = atom_values[1:]
    data_tokens = " ".join(lines[atom_end:]).split()
    expected_count = int(np.prod(dimensions))
    if len(data_tokens) != expected_count:
        raise CubeFormatError(
            f"cube value count is {len(data_tokens)}; expected exactly "
            f"{expected_count}"
        )
    data = _parse_float_tokens(data_tokens, name="scalar values")
    grid = CubeGrid(
        origin=origin,
        step=step,
        shape=tuple(dimensions),  # type: ignore[arg-type]
    )
    return (
        grid,
        data,
        charges,
        coords,
        axes_array,
        header_field,
        header_units,
    )


def _validate_artifact_consistency(
    *,
    cube_path: Path,
    grid: CubeGrid,
    charges: np.ndarray,
    coords: np.ndarray,
    axes: np.ndarray,
    header_field: str,
    header_units: str,
    manifest: CubeManifest,
) -> None:
    if _cube_checksum(cube_path) != manifest.cube_checksum:
        raise CubeIntegrityError("cube byte checksum does not match manifest")
    if tuple(grid.shape) != manifest.dimensions:
        raise CubeIntegrityError("cube dimensions conflict with manifest")
    if header_field != manifest.field_name or header_units != manifest.units:
        raise CubeIntegrityError("cube field or units conflict with manifest")
    if not _mixed_close(
        np.asarray(grid.origin), np.asarray(manifest.origin_bohr)
    ):
        raise CubeIntegrityError("cube origin conflicts with manifest")
    if not _mixed_close(axes, np.asarray(manifest.axes_bohr)):
        raise CubeIntegrityError("cube axes conflict with manifest")
    if not np.array_equal(charges, np.asarray(manifest.atomic_numbers)):
        raise CubeIntegrityError("cube atomic numbers conflict with manifest")
    if not _mixed_close(coords, np.asarray(manifest.geometry_bohr)):
        raise CubeIntegrityError("cube geometry conflicts with manifest")


def read_cube(
    path: str | Path,
    *,
    expected_record: WavefunctionRecord | None = None,
    expected_field_name: str | None = None,
    expected_code_revision: str | None = None,
) -> CubeArtifact:
    """Read an archival cube only after strict manifest validation.

    The recorded code revision is archival provenance, not an implicit gate:
    callers may supply ``expected_code_revision`` when exact-code replay is
    required.  This avoids making legitimate artifacts unreadable after a
    package upgrade.
    """
    cube_path = Path(path)
    sidecar = manifest_path(cube_path)
    manifest = _parse_manifest(sidecar)
    if (
        expected_record is not None
        and manifest.wavefunction_record != expected_record
    ):
        raise ProvenanceConflictError(
            "cube wave-function record conflicts with expected provenance"
        )
    if (
        expected_field_name is not None
        and manifest.field_name != expected_field_name
    ):
        raise ProvenanceConflictError(
            f"cube field {manifest.field_name!r} conflicts with expected "
            f"{expected_field_name!r}"
        )
    if (
        expected_code_revision is not None
        and manifest.code_revision != expected_code_revision
    ):
        raise ProvenanceConflictError(
            "cube code revision conflicts with requested revision"
        )
    (
        grid,
        raw_values,
        charges,
        coords,
        axes,
        header_field,
        header_units,
    ) = _read_cube_text(cube_path)
    values = _validate_values(
        raw_values,
        npts=grid.npts,
        field_name=manifest.field_name,
    )
    _validate_artifact_consistency(
        cube_path=cube_path,
        grid=grid,
        charges=charges,
        coords=coords,
        axes=axes,
        header_field=header_field,
        header_units=header_units,
        manifest=manifest,
    )
    return CubeArtifact(
        grid=grid,
        values=values,
        charges=charges,
        coords=coords,
        manifest=manifest,
    )


__all__ = [
    "CubeArtifact",
    "CubeError",
    "CubeFormatError",
    "CubeIntegrityError",
    "CubeManifest",
    "DEFAULT_MANTISSA_DIGITS",
    "MANIFEST_SCHEMA_VERSION",
    "MANIFEST_SUFFIX",
    "MissingCubeManifestError",
    "manifest_path",
    "read_cube",
    "write_cube",
]
