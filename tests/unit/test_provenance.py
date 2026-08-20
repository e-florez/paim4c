"""TASK-04 durable provenance and light-speed integrity gates."""

from __future__ import annotations

import json
import importlib.util
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest

import paim4c
from paim4c import dhf, fields, provenance, raw_fields
from pyscf import lib
from pyscf.data.nist import LIGHT_SPEED


PHYSICAL = raw_fields.SmallBasisConvention.PHYSICAL


@pytest.fixture(scope="module")
def h2_c40(h2_mol):
    return dhf.run_dhf(h2_mol, conv_tol=1e-11, light_speed=40.0)


def test_run_dhf_produces_complete_typed_record(h2_c40):
    """The live wave function carries every mandatory identity field."""
    record = dhf.get_wavefunction_record(h2_c40)
    assert isinstance(record, paim4c.WavefunctionRecord)
    assert UUID(record.run_id).version == 4
    assert record.light_speed == 40.0
    assert record.mass == 1.0
    assert record.mass_convention == provenance.MASS_CONVENTION
    assert record.small_basis.convention is (
        raw_fields.SmallBasisConvention.UNSCALED_DERIVATIVE
    )
    assert record.small_basis.mass == record.mass
    assert record.small_basis.light_speed == record.light_speed
    expected_scale = 1.0 / (4.0 * record.mass**2 * record.light_speed**2)
    assert record.small_basis.external_density_scale == expected_scale
    np.testing.assert_array_equal(
        record.geometry_bohr, h2_c40.mol.atom_coords()
    )
    np.testing.assert_array_equal(
        record.atomic_numbers, h2_c40.mol.atom_charges()
    )
    np.testing.assert_array_equal(record.occupations, h2_c40.mo_occ)
    np.testing.assert_array_equal(record.orbital_energies, h2_c40.mo_energy)
    assert record.total_energy == h2_c40.e_tot
    assert len(record.basis_identity) == 64
    assert len(record.source_checksum) == 64
    assert record.package_version == paim4c.__version__
    assert provenance.WavefunctionRecord.from_json(record.to_json()) == record


def test_pr08_omitted_equals_explicit_and_conflict_raises(
    h2_c40, probe_points
):
    """The record supplies absent c and rejects every conflicting override."""
    omitted = fields.dirac_fields(
        h2_c40, probe_points, small_basis_convention=PHYSICAL
    )
    explicit = fields.dirac_fields(
        h2_c40,
        probe_points,
        small_basis_convention=PHYSICAL,
        light_speed=40.0,
        mass=1.0,
    )
    for name in ("phi_md", "rho_dirac", "rho_large", "rho_small"):
        np.testing.assert_array_equal(
            getattr(omitted, name), getattr(explicit, name)
        )
    assert omitted.provenance == dhf.get_wavefunction_record(h2_c40)

    with pytest.raises(provenance.ProvenanceConflictError, match="conflicts"):
        fields.dirac_fields(
            h2_c40,
            probe_points,
            small_basis_convention=PHYSICAL,
            light_speed=LIGHT_SPEED,
        )
    with pytest.raises(provenance.ProvenanceConflictError, match="mass"):
        fields.dirac_fields(
            h2_c40,
            probe_points,
            small_basis_convention=PHYSICAL,
            mass=2.0,
        )


def test_checkpoint_roundtrip_restores_and_verifies_record(
    h2_c40, probe_points, tmp_path
):
    """Standard arrays, exact c, run identity, and metadata round-trip."""
    checkpoint = tmp_path / "h2_c40.chk"
    original_record = dhf.save_dhf_checkpoint(h2_c40, checkpoint)
    persisted_record = provenance.read_checkpoint_record(checkpoint)
    assert persisted_record == original_record
    assert persisted_record.small_basis == original_record.small_basis

    loaded = dhf.load_dhf_checkpoint(
        h2_c40.mol, checkpoint, expected_light_speed=40.0
    )
    assert dhf.get_wavefunction_record(loaded) == original_record
    np.testing.assert_array_equal(loaded.mo_coeff, h2_c40.mo_coeff)
    default = fields.dirac_fields(
        loaded, probe_points, small_basis_convention=PHYSICAL
    )
    explicit = fields.dirac_fields(
        loaded,
        probe_points,
        small_basis_convention=PHYSICAL,
        light_speed=40.0,
    )
    np.testing.assert_array_equal(default.rho_dirac, explicit.rho_dirac)

    with pytest.raises(provenance.ProvenanceConflictError, match="conflicts"):
        dhf.load_dhf_checkpoint(
            h2_c40.mol,
            checkpoint,
            expected_light_speed=LIGHT_SPEED,
        )


def test_legacy_and_corrupt_checkpoints_are_rejected(h2_c40, tmp_path):
    """A checkpoint without c or with modified metadata never defaults."""
    legacy = tmp_path / "legacy.chk"
    h2_c40.dump_chk(str(legacy))
    with pytest.raises(provenance.MissingProvenanceError, match="regenerated"):
        dhf.load_dhf_checkpoint(h2_c40.mol, legacy)

    corrupt = tmp_path / "corrupt.chk"
    dhf.save_dhf_checkpoint(h2_c40, corrupt)
    lib.chkfile.dump(
        str(corrupt),
        provenance.RECORD_CHECKSUM_KEY,
        np.bytes_("0" * 64),
    )
    with pytest.raises(provenance.ProvenanceIntegrityError, match="checksum"):
        dhf.load_dhf_checkpoint(h2_c40.mol, corrupt)

    source_corrupt = tmp_path / "source_corrupt.chk"
    dhf.save_dhf_checkpoint(h2_c40, source_corrupt)
    coefficients = lib.chkfile.load(str(source_corrupt), "scf/mo_coeff")
    coefficients[0, 0] += 1e-8
    lib.chkfile.dump(str(source_corrupt), "scf/mo_coeff", coefficients)
    with pytest.raises(
        provenance.ProvenanceIntegrityError, match="source wave-function"
    ):
        dhf.load_dhf_checkpoint(h2_c40.mol, source_corrupt)


def test_dr22_15c0_checkpoint_default_uses_persisted_c(
    h2_mol, probe_points, tmp_path
):
    """The historical 15c0/default-c failure is impossible after reload."""
    c15 = 15.0 * LIGHT_SPEED
    checkpoint = tmp_path / "h2_15c0.chk"
    dhf.run_dhf(
        h2_mol,
        conv_tol=1e-11,
        light_speed=c15,
        checkpoint=checkpoint,
    )
    loaded = dhf.load_dhf_checkpoint(h2_mol, checkpoint)
    assert dhf.get_wavefunction_record(loaded).light_speed == c15
    default = fields.dirac_fields(
        loaded, probe_points, small_basis_convention=PHYSICAL
    )
    explicit = fields.dirac_fields(
        loaded,
        probe_points,
        small_basis_convention=PHYSICAL,
        light_speed=c15,
    )
    np.testing.assert_array_equal(default.rho_dirac, explicit.rho_dirac)
    with pytest.raises(provenance.ProvenanceConflictError):
        fields.dirac_fields(
            loaded,
            probe_points,
            small_basis_convention=PHYSICAL,
            light_speed=LIGHT_SPEED,
        )


def test_field_npz_embeds_and_verifies_source_record(h2_c40, h2_dhf, tmp_path):
    """NPZ fields carry the full record plus record/source/payload hashes."""
    record = dhf.get_wavefunction_record(h2_c40)
    path = tmp_path / "phi_md.npz"
    phi = np.linspace(-0.2, 1.0, 19)
    checksum = provenance.save_field_npz(
        path,
        record,
        phi_md=phi,
        origin=np.zeros(3),
        shape=np.array([19, 1, 1]),
    )
    loaded = provenance.load_field_npz(path, expected_record=record)
    assert loaded.record == record
    assert loaded.artifact_checksum == checksum
    np.testing.assert_array_equal(loaded.arrays["phi_md"], phi)
    with pytest.raises(provenance.ProvenanceConflictError, match="conflicts"):
        provenance.load_field_npz(
            path, expected_record=dhf.get_wavefunction_record(h2_dhf)
        )
    with np.load(path, allow_pickle=False) as archive:
        assert {
            provenance.ARTIFACT_RECORD_JSON,
            provenance.ARTIFACT_RECORD_CHECKSUM,
            provenance.ARTIFACT_SOURCE_CHECKSUM,
            provenance.ARTIFACT_CHECKSUM,
        }.issubset(archive.files)
        payload = {
            name: np.array(archive[name], copy=True) for name in archive.files
        }

    payload["phi_md"][0] += 1.0
    np.savez_compressed(path, **payload)
    with pytest.raises(provenance.ProvenanceIntegrityError, match="payload"):
        provenance.load_field_npz(path)

    legacy = tmp_path / "legacy_phi.npz"
    np.savez_compressed(legacy, phi_md=phi)
    with pytest.raises(provenance.MissingProvenanceError, match="regenerated"):
        provenance.load_field_npz(legacy)


def test_hi_study_uses_verified_loaders_only():
    """The HI reproduction no longer reconstructs a bare scf.DHF object."""
    study = (
        Path(__file__).resolve().parents[2]
        / "studies"
        / "hi_cv3z_reproduce.py"
    ).read_text()
    assert "dhf.load_dhf_checkpoint" in study
    assert "provenance.load_field_npz" in study
    assert "provenance.save_field_npz" in study
    assert "scf.DHF" not in study
    assert "lib.chkfile.load" not in study


def test_hi_successor_loader_roundtrips_record(h2_mol, tmp_path):
    """The study's public load-or-run path preserves the same run identity."""
    study_path = (
        Path(__file__).resolve().parents[2]
        / "studies"
        / "hi_cv3z_reproduce.py"
    )
    spec = importlib.util.spec_from_file_location(
        "task04_hi_study", study_path
    )
    assert spec is not None and spec.loader is not None
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)

    checkpoint = tmp_path / "study_h2_c40.chk"
    created = study.load_or_run(h2_mol, checkpoint, light_speed=40.0)
    created_record = dhf.get_wavefunction_record(created)
    loaded = study.load_or_run(h2_mol, checkpoint, light_speed=40.0)
    assert dhf.get_wavefunction_record(loaded) == created_record


def test_record_json_is_plain_machine_readable_data(h2_c40):
    """The persisted representation requires no pickle or Python objects."""
    data = json.loads(dhf.get_wavefunction_record(h2_c40).to_json())
    assert data["light_speed"] == 40.0
    assert data["small_basis"]["convention"] == "unscaled_derivative"
    assert data["source_checksum"]
