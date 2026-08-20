"""DHF drivers robust to linearly dependent bases.

PySCF's ``dhf.get_occ`` counts positronic states as ``nao_2c``; when
the overlap-based canonical orthogonalization removes vectors (common
for uncontracted heavy-atom bases), the electronic branch shifts and
aufbau silently skips the lowest electronic spinors, converging to a
core-hole SCF solution (observed: HCl/unc-cc-pvdz lands ~104 Ha too
high). The driver here occupies the lowest ``nelectron`` states above
the positronic gap (energy > -c^2) instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.linalg

from paim4c.provenance import (
    WavefunctionRecord,
    attach_wavefunction_record,
    create_wavefunction_record,
    get_wavefunction_record,
    load_dhf_checkpoint,
    save_dhf_checkpoint,
)
from pyscf import lib, scf
from pyscf.data.nist import LIGHT_SPEED


def run_dhf(
    mol,
    conv_tol: float = 1e-9,
    light_speed: float | None = None,
    max_cycle: int = 100,
    checkpoint: str | Path | None = None,
):
    """Run a 4c DHF calculation with gap-aware occupation.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        The molecule (closed shell).
    conv_tol : float
        SCF energy convergence threshold.
    light_speed : float, optional
        Overrides the speed of light (Hartree a.u.); the SCF runs
        inside ``pyscf.lib.light_speed``.
    max_cycle : int
        Maximum SCF iterations.
    checkpoint : path-like, optional
        Durable PySCF checkpoint. The standard SCF arrays and typed paim4c
        provenance record are both written and verified before return.

    Returns
    -------
    pyscf.scf.dhf.DHF
        Converged mean-field object.

    Raises
    ------
    RuntimeError
        If the SCF does not converge.
    """
    c = LIGHT_SPEED if light_speed is None else light_speed
    nelec = mol.nelectron

    def gap_occ(mo_energy=None, mo_coeff=None):
        e = mo_energy
        occ = np.zeros_like(e)
        electronic = np.where(e > -c * c)[0]
        occ[electronic[:nelec]] = 1
        return occ

    def balanced_eig(h, s, **kwargs):
        d = 1.0 / np.sqrt(np.abs(s.diagonal().real))
        hb = d[:, None] * h * d
        sb = d[:, None] * s * d
        e, v = scipy.linalg.eigh(hb, sb)
        return e, d[:, None] * v

    def build_and_run():
        mf = scf.DHF(mol)
        mf.conv_tol = conv_tol
        mf.max_cycle = max_cycle
        if checkpoint is not None:
            mf.chkfile = str(checkpoint)
        mf.get_occ = gap_occ
        mf.eig = balanced_eig
        mf.kernel()
        return mf

    if light_speed is None:
        mf = build_and_run()
    else:
        with lib.light_speed(light_speed):
            mf = build_and_run()
    if not mf.converged:
        raise RuntimeError(f"DHF did not converge (E = {mf.e_tot:.8f})")

    occ_idx = np.nonzero(mf.mo_occ)[0]
    homo = mf.mo_energy[occ_idx[-1]]
    lumo_candidates = mf.mo_energy[mf.mo_energy > homo]
    if lumo_candidates.size and (lumo_candidates.min() - homo) < 1e-6:
        raise RuntimeError(
            "degenerate HOMO: aufbau occupation is ambiguous; "
            "fractional occupations are outside contract scope (C4)"
        )
    record = create_wavefunction_record(mf, light_speed=c)
    attach_wavefunction_record(mf, record)
    if checkpoint is not None:
        save_dhf_checkpoint(mf, checkpoint)
    return mf


__all__ = [
    "WavefunctionRecord",
    "get_wavefunction_record",
    "load_dhf_checkpoint",
    "run_dhf",
    "save_dhf_checkpoint",
]
