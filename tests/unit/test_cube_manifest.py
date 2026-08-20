"""TASK-05 archival cube, manifest, and contract-strength round trips."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from paim4c import cube, fields, grid, provenance, raw_fields


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _mixed_error(left, right) -> float:
    left = np.asarray(left)
    right = np.asarray(right)
    scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
    return float(np.max(np.abs(left - right) / scale, initial=0.0))


def _manifest_document(path: Path) -> dict:
    return json.loads(cube.manifest_path(path).read_text(encoding="utf-8"))


def _write_manifest_document(
    path: Path, document: dict, *, resign: bool
) -> None:
    if resign:
        document["manifest_checksum"] = sha256(
            _canonical_json(document["payload"]).encode("utf-8")
        ).hexdigest()
    cube.manifest_path(path).write_text(
        _canonical_json(document) + "\n", encoding="utf-8"
    )


def _refresh_cube_checksum(path: Path) -> None:
    document = _manifest_document(path)
    document["payload"]["cube_checksum"] = sha256(
        path.read_bytes()
    ).hexdigest()
    _write_manifest_document(path, document, resign=True)


def _replace_cube_line(path: Path, index: int, tokens: list[str]) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[index] = " ".join(tokens)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _refresh_cube_checksum(path)


def _small_grid() -> grid.CubeGrid:
    return grid.CubeGrid(
        origin=np.array([-1.234567219, 0.331176489, -0.713579246]),
        step=np.array([0.123456432, 0.098765173, 0.077777349]),
        shape=(11, 10, 10),
    )


def _write_field_cube(path, mol, mf, *, field_name="phi_md"):
    lattice = _small_grid()
    evaluated = fields.dirac_fields(
        mf, lattice.points(), small_basis_convention=PHYSICAL
    )
    values = getattr(evaluated, field_name)
    manifest = cube.write_cube(
        path,
        lattice,
        values,
        mol.atom_charges(),
        mol.atom_coords(),
        field_name=field_name,
        record=evaluated.provenance,
        small_basis=evaluated.small_basis,
    )
    return lattice, evaluated, values, manifest


@pytest.mark.parametrize("field_name", ["phi_md", "rho_dirac"])
def test_contract_dual_roundtrip_at_1100_points(
    tmp_path, h2_mol, h2_dhf, field_name
):
    """Section 7D.3: both canonical 4c fields meet the dual 1e-10 test."""
    path = tmp_path / f"{field_name}.cube"
    original_grid, evaluated, direct, manifest = _write_field_cube(
        path, h2_mol, h2_dhf, field_name=field_name
    )
    artifact = cube.read_cube(
        path,
        expected_record=evaluated.provenance,
        expected_field_name=field_name,
        expected_code_revision=manifest.code_revision,
    )
    assert original_grid.npts == 1100
    assert _mixed_error(artifact.values, direct) <= 1e-10
    reloaded = fields.dirac_fields(
        h2_dhf,
        artifact.grid.points(),
        small_basis_convention=PHYSICAL,
    )
    assert (
        _mixed_error(artifact.values, getattr(reloaded, field_name)) <= 1e-10
    )
    assert (
        _mixed_error(artifact.grid.points(), original_grid.points()) <= 5e-15
    )


def test_manifest_is_complete_typed_and_bound(tmp_path, h2_mol, h2_dhf):
    path = tmp_path / "rho_dirac.cube"
    lattice, evaluated, _, written = _write_field_cube(
        path, h2_mol, h2_dhf, field_name="rho_dirac"
    )
    artifact = cube.read_cube(path)
    manifest = artifact.manifest
    document = _manifest_document(path)

    assert manifest == written
    assert manifest.schema_version == cube.MANIFEST_SCHEMA_VERSION
    assert manifest.field_name == "rho_dirac"
    assert manifest.units == "a0^-3"
    assert manifest.light_speed == evaluated.provenance.light_speed
    assert manifest.mass == evaluated.provenance.mass
    assert manifest.mass_convention == evaluated.provenance.mass_convention
    assert manifest.small_basis == evaluated.small_basis
    assert manifest.small_basis != evaluated.provenance.small_basis
    assert manifest.geometry_bohr == evaluated.provenance.geometry_bohr
    assert manifest.atomic_numbers == evaluated.provenance.atomic_numbers
    assert np.array_equal(manifest.origin_bohr, lattice.origin)
    assert np.array_equal(manifest.axes_bohr, np.diag(lattice.step))
    assert manifest.dimensions == lattice.shape
    assert manifest.occupations_reference.endswith("#occupations")
    assert manifest.code_revision.startswith("sha256:")
    assert manifest.source_wavefunction_checksum == (
        evaluated.provenance.source_checksum
    )
    assert manifest.wavefunction_record == evaluated.provenance
    assert manifest.cube_checksum == sha256(path.read_bytes()).hexdigest()
    assert (
        document["manifest_checksum"]
        == sha256(
            _canonical_json(document["payload"]).encode("utf-8")
        ).hexdigest()
    )


def test_missing_malformed_schema_and_required_key_manifests_raise(
    tmp_path, h2_mol, h2_dhf
):
    path = tmp_path / "phi.cube"
    _write_field_cube(path, h2_mol, h2_dhf)
    sidecar = cube.manifest_path(path)
    good_text = sidecar.read_text(encoding="utf-8")

    sidecar.unlink()
    with pytest.raises(cube.MissingCubeManifestError):
        cube.read_cube(path)

    sidecar.write_text("{not-json", encoding="utf-8")
    with pytest.raises(cube.CubeIntegrityError):
        cube.read_cube(path)

    sidecar.write_text(good_text, encoding="utf-8")
    document = _manifest_document(path)
    document["payload"]["schema_version"] = 999
    _write_manifest_document(path, document, resign=True)
    with pytest.raises(cube.CubeIntegrityError, match="unsupported"):
        cube.read_cube(path)

    sidecar.write_text(good_text, encoding="utf-8")
    document = _manifest_document(path)
    del document["payload"]["field_name"]
    _write_manifest_document(path, document, resign=True)
    with pytest.raises(cube.CubeIntegrityError, match="keys"):
        cube.read_cube(path)


def test_manifest_tamper_record_and_source_checksum_raise(
    tmp_path, h2_mol, h2_dhf
):
    path = tmp_path / "phi.cube"
    _write_field_cube(path, h2_mol, h2_dhf)
    sidecar = cube.manifest_path(path)
    good_text = sidecar.read_text(encoding="utf-8")

    document = _manifest_document(path)
    document["payload"]["units"] = "tampered"
    _write_manifest_document(path, document, resign=False)
    with pytest.raises(cube.CubeIntegrityError, match="manifest checksum"):
        cube.read_cube(path)

    sidecar.write_text(good_text, encoding="utf-8")
    document = _manifest_document(path)
    document["payload"]["wavefunction_record"]["total_energy"] += 1e-6
    _write_manifest_document(path, document, resign=True)
    with pytest.raises(cube.CubeIntegrityError, match="record checksum"):
        cube.read_cube(path)

    sidecar.write_text(good_text, encoding="utf-8")
    document = _manifest_document(path)
    document["payload"]["source_wavefunction_checksum"] = "0" * 64
    _write_manifest_document(path, document, resign=True)
    with pytest.raises(cube.CubeIntegrityError, match="source checksum"):
        cube.read_cube(path)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("schema_version", 1.0),
        ("dimensions", [11.5, 10, 10]),
        ("atomic_numbers", [1.5, 1]),
    ],
)
def test_manifest_integer_fields_reject_nonintegers(
    tmp_path, h2_mol, h2_dhf, field, replacement
):
    path = tmp_path / f"integer-{field}.cube"
    _write_field_cube(path, h2_mol, h2_dhf)
    document = _manifest_document(path)
    document["payload"][field] = replacement
    _write_manifest_document(path, document, resign=True)
    with pytest.raises(cube.CubeIntegrityError, match="integer"):
        cube.read_cube(path)


def test_cube_byte_tamper_swapped_sidecars_and_cross_checks_raise(
    tmp_path, h2_mol, h2_dhf
):
    first = tmp_path / "first.cube"
    second = tmp_path / "second.cube"
    _write_field_cube(first, h2_mol, h2_dhf)
    second_grid = grid.CubeGrid(
        origin=np.array([-0.91, -0.82, -0.73]),
        step=np.array([0.13, 0.14, 0.15]),
        shape=(11, 10, 10),
    )
    second_fields = fields.dirac_fields(
        h2_dhf, second_grid.points(), small_basis_convention=PHYSICAL
    )
    cube.write_cube(
        second,
        second_grid,
        second_fields.phi_md,
        h2_mol.atom_charges(),
        h2_mol.atom_coords(),
        field_name="phi_md",
        record=second_fields.provenance,
        small_basis=second_fields.small_basis,
    )

    text = first.read_text(encoding="utf-8")
    first.write_text(text.replace("E", "e", 1), encoding="utf-8")
    with pytest.raises(cube.CubeIntegrityError, match="cube byte checksum"):
        cube.read_cube(first)

    first.write_text(text, encoding="utf-8")
    shutil.copyfile(cube.manifest_path(second), cube.manifest_path(first))
    with pytest.raises(cube.CubeIntegrityError, match="cube byte checksum"):
        cube.read_cube(first)

    shutil.copyfile(cube.manifest_path(second), cube.manifest_path(first))
    shutil.copyfile(second, first)
    lines = first.read_text(encoding="utf-8").splitlines()
    origin_tokens = lines[2].split()
    origin_tokens[1] = f"{float(origin_tokens[1]) + 1e-8:.15E}"
    _replace_cube_line(first, 2, origin_tokens)
    with pytest.raises(cube.CubeIntegrityError, match="origin conflicts"):
        cube.read_cube(first)


@pytest.mark.parametrize("mode", ["short", "extra", "nan", "inf"])
def test_value_count_and_finiteness_validation_raise(
    tmp_path, h2_mol, h2_dhf, mode
):
    path = tmp_path / f"{mode}.cube"
    _write_field_cube(path, h2_mol, h2_dhf)
    lines = path.read_text(encoding="utf-8").splitlines()
    if mode == "short":
        tokens = lines[-1].split()
        lines[-1] = " ".join(tokens[:-1])
    elif mode == "extra":
        lines[-1] += " 0.0"
    else:
        tokens = lines[-1].split()
        tokens[-1] = mode
        lines[-1] = " ".join(tokens)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _refresh_cube_checksum(path)
    with pytest.raises(cube.CubeFormatError):
        cube.read_cube(path)


@pytest.mark.parametrize(
    ("line_index", "token_index", "replacement", "message"),
    [
        (2, 1, "nan", "origin"),
        (3, 2, "1.0E-3", "non-axis-aligned"),
        (6, 2, "inf", "atom record"),
        (3, 0, "0", "dimension"),
    ],
)
def test_lattice_geometry_and_dimension_validation_raise(
    tmp_path,
    h2_mol,
    h2_dhf,
    line_index,
    token_index,
    replacement,
    message,
):
    path = tmp_path / f"header-{line_index}-{token_index}.cube"
    _write_field_cube(path, h2_mol, h2_dhf)
    lines = path.read_text(encoding="utf-8").splitlines()
    tokens = lines[line_index].split()
    tokens[token_index] = replacement
    _replace_cube_line(path, line_index, tokens)
    with pytest.raises(cube.CubeFormatError, match=message):
        cube.read_cube(path)


def test_malformed_header_lengths_raise(tmp_path, h2_mol, h2_dhf):
    path = tmp_path / "header.cube"
    _write_field_cube(path, h2_mol, h2_dhf)
    lines = path.read_text(encoding="utf-8").splitlines()
    tokens = lines[3].split()
    _replace_cube_line(path, 3, tokens[:-1])
    with pytest.raises(cube.CubeFormatError, match="four fields"):
        cube.read_cube(path)


def test_writer_rejects_invalid_values_and_metadata(tmp_path, h2_mol, h2_dhf):
    path = tmp_path / "bad.cube"
    lattice = _small_grid()
    evaluated = fields.dirac_fields(
        h2_dhf, lattice.points(), small_basis_convention=PHYSICAL
    )
    kwargs = {
        "charges": h2_mol.atom_charges(),
        "coords": h2_mol.atom_coords(),
        "field_name": "phi_md",
        "record": evaluated.provenance,
        "small_basis": evaluated.small_basis,
    }
    invalid = np.array(evaluated.phi_md, copy=True)
    invalid[0] = np.nan
    with pytest.raises(cube.CubeFormatError, match="NaN"):
        cube.write_cube(path, lattice, invalid, **kwargs)
    with pytest.raises(cube.CubeFormatError, match="count"):
        cube.write_cube(path, lattice, evaluated.phi_md[:-1], **kwargs)
    with pytest.raises(cube.CubeFormatError, match="digits"):
        cube.write_cube(path, lattice, evaluated.phi_md, digits=8, **kwargs)
    with pytest.raises(cube.CubeFormatError, match="typed NR source"):
        cube.write_cube(
            path,
            lattice,
            np.abs(evaluated.phi_md),
            **(kwargs | {"field_name": "rho_schrodinger"}),
        )
    for bad_field, bad_units in (
        ("", "a0^-3"),
        ("phi_md\nforged", "a0^-3"),
        ("phi_md units=forged", "a0^-3"),
        ("phi_md", ""),
        (17, "a0^-3"),
    ):
        identity_path = (
            tmp_path / f"identity-{len(list(tmp_path.iterdir()))}.cube"
        )
        with pytest.raises(cube.CubeFormatError):
            cube.write_cube(
                identity_path,
                lattice,
                evaluated.phi_md,
                **(kwargs | {"field_name": bad_field, "units": bad_units}),
            )
        assert not identity_path.exists()

    wrong_scale = raw_fields.SmallBasisMetadata(
        convention=evaluated.small_basis.convention,
        mass=evaluated.small_basis.mass,
        light_speed=evaluated.small_basis.light_speed,
        external_density_scale=1.0,
        k_operator=evaluated.small_basis.k_operator,
    )
    with pytest.raises(cube.CubeIntegrityError, match="density scale"):
        cube.write_cube(
            path,
            lattice,
            evaluated.phi_md,
            **(kwargs | {"small_basis": wrong_scale}),
        )


def test_density_positivity_and_phi_indefiniteness(tmp_path, h2_mol, h2_dhf):
    lattice = grid.CubeGrid(
        origin=np.array([-0.1, -0.2, -0.3]),
        step=np.array([0.1, 0.1, 0.1]),
        shape=(10, 10, 10),
    )
    record = provenance.get_wavefunction_record(h2_dhf)
    metadata = raw_fields.small_basis_metadata(
        PHYSICAL, mass=record.mass, light_speed=record.light_speed
    )
    negative = np.ones(lattice.npts)
    negative[0] = 1e5
    negative[17] = -1e-8

    with pytest.raises(cube.CubeFormatError, match="positivity"):
        cube.write_cube(
            tmp_path / "rho.cube",
            lattice,
            negative,
            h2_mol.atom_charges(),
            h2_mol.atom_coords(),
            field_name="rho_dirac",
            record=record,
            small_basis=metadata,
        )

    phi_path = tmp_path / "phi.cube"
    cube.write_cube(
        phi_path,
        lattice,
        negative,
        h2_mol.atom_charges(),
        h2_mol.atom_coords(),
        field_name="phi_md",
        record=record,
        small_basis=metadata,
    )
    artifact = cube.read_cube(phi_path)
    assert artifact.values[17] == -1e-8

    for density_name in ("rho_dirac", "rho_schrodinger"):
        document = _manifest_document(phi_path)
        document["payload"]["field_name"] = density_name
        lines = phi_path.read_text(encoding="utf-8").splitlines()
        lines[1] = f"paim4c field={density_name} units=a0^-3"
        phi_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        document["payload"]["cube_checksum"] = sha256(
            phi_path.read_bytes()
        ).hexdigest()
        _write_manifest_document(phi_path, document, resign=True)
        with pytest.raises(cube.CubeFormatError, match="positivity"):
            cube.read_cube(phi_path)
        # Restore a scientifically truthful indefinite-field manifest.
        document["payload"]["field_name"] = "phi_md"
        lines[1] = "paim4c field=phi_md units=a0^-3"
        phi_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        document["payload"]["cube_checksum"] = sha256(
            phi_path.read_bytes()
        ).hexdigest()
        _write_manifest_document(phi_path, document, resign=True)

    roundoff_path = tmp_path / "rho-roundoff.cube"
    roundoff = np.ones(lattice.npts)
    roundoff[11] = -4e-13
    cube.write_cube(
        roundoff_path,
        lattice,
        roundoff,
        h2_mol.atom_charges(),
        h2_mol.atom_coords(),
        field_name="rho_dirac",
        record=record,
        small_basis=metadata,
    )
    assert cube.read_cube(roundoff_path).values[11] == -4e-13


def test_expected_record_field_and_revision_conflicts(
    tmp_path, h2_mol, h2_dhf, hf_dhf
):
    path = tmp_path / "phi.cube"
    _, evaluated, _, manifest = _write_field_cube(path, h2_mol, h2_dhf)
    assert cube.read_cube(
        path,
        expected_record=evaluated.provenance,
        expected_field_name="phi_md",
        expected_code_revision=manifest.code_revision,
    )
    with pytest.raises(provenance.ProvenanceConflictError):
        cube.read_cube(
            path, expected_record=provenance.get_wavefunction_record(hf_dhf)
        )
    with pytest.raises(provenance.ProvenanceConflictError):
        cube.read_cube(path, expected_field_name="rho_dirac")
    with pytest.raises(provenance.ProvenanceConflictError):
        cube.read_cube(path, expected_code_revision="sha256:" + "0" * 64)


def test_multiwfn_compatible_header_and_free_format_values(
    tmp_path, h2_mol, h2_dhf
):
    path = tmp_path / "phi.cube"
    lattice, _, _, _ = _write_field_cube(path, h2_mol, h2_dhf)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines[2].split()) == 4
    assert [int(lines[index].split()[0]) for index in range(3, 6)] == list(
        lattice.shape
    )
    assert all(len(lines[index].split()) == 4 for index in range(3, 6))
    atom_end = 6 + len(h2_mol.atom_charges())
    values = [float(token) for token in " ".join(lines[atom_end:]).split()]
    assert len(values) == lattice.npts
