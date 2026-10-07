"""Canonical QTAIM scalar fields from PySCF wave functions.

Implements the modified-Dirac basin field phi^MD, the Dirac density rho^D,
and the nonrelativistic density rho^S on arbitrary point sets. The repository
README records the equations, conventions, validation scope, and literature.

Conventions (Hartree atomic units, verified against PySCF 2.14):
- ``mol.eval_gto("GTOval_spinor")`` returns the scalar 2-spinor AO
  values, shape (2, npts, nao_2c).
- ``mol.eval_gto("GTOval_sp_spinor")`` returns (sigma.p) chi with no
  1/(2c) factor, so Psi^S = (ao_sp @ C_S) / (2 c).
- DHF ``mo_coeff`` rows are ordered [large; small]; the small
  coefficients in the shared scalar basis ARE the pseudo-large
  (modified Dirac) coefficients: Phi = ao_L @ C_S.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paim4c import provenance, raw_fields

CHUNK = 4000
SmallBasisConvention = raw_fields.SmallBasisConvention
SmallBasisMetadata = raw_fields.SmallBasisMetadata


@dataclass(slots=True, frozen=True)
class DiracFields:
    """Canonical pointwise fields from a 4c DHF wave function.

    Attributes
    ----------
    phi_md : np.ndarray
        Modified-Dirac basin scalar.
    rho_dirac : np.ndarray
        Dirac density Psi^L+ Psi^L + Psi^S+ Psi^S.
    rho_large : np.ndarray
        Large-component density Psi^L+ Psi^L.
    rho_small : np.ndarray
        Small-component density Psi^S+ Psi^S.
    small_basis : SmallBasisMetadata
        Selected and validated small-basis convention for this evaluation.
    provenance : provenance.WavefunctionRecord
        Authoritative source-wavefunction identity.
    """

    phi_md: np.ndarray
    rho_dirac: np.ndarray
    rho_large: np.ndarray
    rho_small: np.ndarray
    small_basis: SmallBasisMetadata
    provenance: provenance.WavefunctionRecord


def _occupied_coefficients(
    mf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split selected DHF coefficients and retain explicit weights.

    Parameters
    ----------
    mf : pyscf.scf.dhf.DHF
        Converged 4c mean-field object.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(C_L, C_Phi, f)``, with coefficient shapes
        ``(nao_2c, nocc)`` and explicit occupations ``f``.
    """
    n2c = mf.mol.nao_2c()
    occ = np.nonzero(mf.mo_occ)[0]
    return (
        mf.mo_coeff[:n2c, occ],
        mf.mo_coeff[n2c:, occ],
        np.asarray(mf.mo_occ[occ]),
    )


def dirac_fields(
    mf,
    coords: np.ndarray,
    *,
    small_basis_convention: SmallBasisConvention | str,
    light_speed: float | None = None,
    mass: float | None = None,
    external_small_scale: float | None = None,
) -> DiracFields:
    """Evaluate canonical ``phi_md`` and ``rho_dirac`` on points.

    Parameters
    ----------
    mf : pyscf.scf.dhf.DHF
        Converged 4c mean-field object.
    coords : np.ndarray
        Cartesian points, shape (npts, 3), Bohr.
    light_speed : float, optional
        Must exactly equal the typed wave-function record. When omitted,
        the persisted record value is used.
    small_basis_convention : SmallBasisConvention or str
        ``physical`` constructs ``K Phi/(2 m c)`` before contraction;
        ``unscaled_derivative`` contracts ``K Phi`` and applies the
        density-level ``1/(4 m^2 c^2)`` factor.
    mass : float, optional
        Must exactly equal the record's electron-mass convention. When
        omitted, the record value is used.
    external_small_scale : float, optional
        Explicit unscaled-derivative density factor. When supplied it must
        equal ``1/(4 m^2 c^2)``; it is forbidden for a physical basis.

    Returns
    -------
    DiracFields
        Canonical fields, component diagnostics, and convention metadata.
    """
    c, resolved_mass, record = provenance.resolve_evaluation_constants(
        mf, light_speed=light_speed, mass=mass
    )
    metadata = raw_fields.small_basis_metadata(
        small_basis_convention,
        mass=resolved_mass,
        light_speed=c,
        external_small_scale=external_small_scale,
    )
    mol = mf.mol
    cl, cs, occupations = _occupied_coefficients(mf)
    npts = coords.shape[0]
    out = {
        name: np.empty(npts)
        for name in ("phi_md", "rho_dirac", "rho_large", "rho_small")
    }
    for lo in range(0, npts, CHUNK):
        hi = min(lo + CHUNK, npts)
        block = coords[lo:hi]
        ao_l = mol.eval_gto("GTOval_spinor", block)
        ao_sp = mol.eval_gto("GTOval_sp_spinor", block)
        psi_l = np.einsum("sgm,mi->sgi", ao_l, cl, optimize=True)
        phi = np.einsum("sgm,mi->sgi", ao_l, cs, optimize=True)
        sp_phi = np.einsum("sgm,mi->sgi", ao_sp, cs, optimize=True)
        raw_large = psi_l.transpose(1, 2, 0)
        raw_phi = phi.transpose(1, 2, 0)
        raw_k_phi = sp_phi.transpose(1, 2, 0)
        small_arguments = {}
        if metadata.convention is SmallBasisConvention.PHYSICAL:
            small_arguments["small"] = raw_k_phi / (2.0 * resolved_mass * c)
        else:
            small_arguments["k_phi"] = raw_k_phi
        primary = raw_fields.evaluate_spinor_fields(
            raw_large,
            raw_phi,
            occupations,
            small_basis_convention=metadata.convention,
            mass=resolved_mass,
            light_speed=c,
            external_small_scale=external_small_scale,
            **small_arguments,
        )
        out["phi_md"][lo:hi] = primary.phi_md
        out["rho_dirac"][lo:hi] = primary.rho_dirac
        out["rho_large"][lo:hi] = primary.rho_large
        out["rho_small"][lo:hi] = primary.rho_small
    return DiracFields(**out, small_basis=metadata, provenance=record)


def phi_md_from_dm(mf, coords: np.ndarray) -> np.ndarray:
    """Assemble phi^MD by density-matrix block contraction.

    Independent route for acceptance test T1: builds
    Pbar = P^Ll + P^lL - P^ll (corrected P2 Eq. 30) and contracts with
    the scalar spinor AO pair chi_mu chi_nu^*.

    Parameters
    ----------
    mf : pyscf.scf.dhf.DHF
        Converged 4c mean-field object.
    coords : np.ndarray
        Cartesian points, shape (npts, 3), Bohr.

    Returns
    -------
    np.ndarray
        phi^MD values, shape (npts,), real part of the contraction.
    """
    mol = mf.mol
    cl, cs, occupations = _occupied_coefficients(mf)
    npts = coords.shape[0]
    vals = np.empty(npts)
    for lo in range(0, npts, CHUNK):
        hi = min(lo + CHUNK, npts)
        ao_l = mol.eval_gto("GTOval_spinor", coords[lo:hi])
        phi_md, _ = raw_fields.evaluate_phi_md_from_basis(
            ao_l.transpose(1, 0, 2), cl, cs, occupations
        )
        vals[lo:hi] = phi_md
    return vals


def phi_md_gradient(mf, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """phi^MD and its analytic gradient on points.

    Uses first-derivative spinor AOs only:
    grad phi = 2 Re[(grad Psi^L)+ Phi + Psi^L+ (grad Phi)]
               - 2 Re[Phi+ (grad Phi)].

    Parameters
    ----------
    mf : pyscf.scf.dhf.DHF
        Converged 4c mean-field object.
    coords : np.ndarray
        Cartesian points, shape (npts, 3), Bohr.
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (phi, grad) with shapes (npts,) and (npts, 3).
    """
    mol = mf.mol
    cl, cs, occupations = _occupied_coefficients(mf)
    npts = coords.shape[0]
    phi_v = np.empty(npts)
    grad_v = np.empty((npts, 3))
    for lo in range(0, npts, CHUNK):
        hi = min(lo + CHUNK, npts)
        block = coords[lo:hi]
        ao_l = mol.eval_gto("GTOval_spinor", block)
        ao_ip = mol.eval_gto("GTOval_ip_spinor", block)
        psi_l = np.einsum("sgm,mi->sgi", ao_l, cl, optimize=True)
        phi = np.einsum("sgm,mi->sgi", ao_l, cs, optimize=True)
        d_psi = np.einsum("skgm,mi->skgi", ao_ip, cl, optimize=True)
        d_phi = np.einsum("skgm,mi->skgi", ao_ip, cs, optimize=True)
        phi_block, gradient_block = raw_fields.evaluate_phi_md(
            psi_l.transpose(1, 2, 0),
            phi.transpose(1, 2, 0),
            occupations,
            gradient_large=d_psi.transpose(2, 1, 3, 0),
            gradient_pseudo_large=d_phi.transpose(2, 1, 3, 0),
        )
        if gradient_block is None:
            raise RuntimeError("raw gradient evaluator returned no gradient")
        phi_v[lo:hi] = phi_block
        grad_v[lo:hi] = gradient_block
    return phi_v, grad_v


def rho_dirac_gradient(
    mf,
    coords: np.ndarray,
    *,
    small_basis_convention: SmallBasisConvention | str,
    light_speed: float | None = None,
    mass: float | None = None,
    external_small_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Physical Dirac density and its analytic Cartesian gradient.

    The small-component derivative uses PySCF's analytic
    ``GTOval_ipsp_spinor`` basis, so critical-point refinement does not
    differentiate sampled density values.
    """
    c, resolved_mass, _ = provenance.resolve_evaluation_constants(
        mf, light_speed=light_speed, mass=mass
    )
    metadata = raw_fields.small_basis_metadata(
        small_basis_convention,
        mass=resolved_mass,
        light_speed=c,
        external_small_scale=external_small_scale,
    )
    cl, cs, occupations = _occupied_coefficients(mf)
    npts = coords.shape[0]
    values = np.empty(npts)
    gradients = np.empty((npts, 3))
    for lo in range(0, npts, CHUNK):
        hi = min(lo + CHUNK, npts)
        block = coords[lo:hi]
        ao_l = mf.mol.eval_gto("GTOval_spinor", block)
        ao_ip = mf.mol.eval_gto("GTOval_ip_spinor", block)
        ao_sp = mf.mol.eval_gto("GTOval_sp_spinor", block)
        ao_ipsp = mf.mol.eval_gto("GTOval_ipsp_spinor", block)
        large = np.einsum("sgm,mi->sgi", ao_l, cl, optimize=True).transpose(
            1, 2, 0
        )
        gradient_large = np.einsum(
            "skgm,mi->skgi", ao_ip, cl, optimize=True
        ).transpose(2, 1, 3, 0)
        k_phi = np.einsum("sgm,mi->sgi", ao_sp, cs, optimize=True).transpose(
            1, 2, 0
        )
        gradient_k_phi = np.einsum(
            "skgm,mi->skgi", ao_ipsp, cs, optimize=True
        ).transpose(2, 1, 3, 0)
        if metadata.convention is SmallBasisConvention.PHYSICAL:
            small = k_phi / (2.0 * resolved_mass * c)
            gradient_small = gradient_k_phi / (2.0 * resolved_mass * c)
            density = raw_fields.evaluate_rho_dirac(
                large,
                occupations,
                small_basis_convention=metadata.convention,
                small=small,
                mass=resolved_mass,
                light_speed=c,
            )
        else:
            small = k_phi
            gradient_small = gradient_k_phi
            density = raw_fields.evaluate_rho_dirac(
                large,
                occupations,
                small_basis_convention=metadata.convention,
                k_phi=small,
                mass=resolved_mass,
                light_speed=c,
                external_small_scale=external_small_scale,
            )
        large_gradient_complex = np.einsum(
            "gais,gis,i->ga",
            gradient_large.conj(),
            large,
            occupations,
            optimize=True,
        ) + np.einsum(
            "gis,gais,i->ga",
            large.conj(),
            gradient_large,
            occupations,
            optimize=True,
        )
        small_gradient_complex = np.einsum(
            "gais,gis,i->ga",
            gradient_small.conj(),
            small,
            occupations,
            optimize=True,
        ) + np.einsum(
            "gis,gais,i->ga",
            small.conj(),
            gradient_small,
            occupations,
            optimize=True,
        )
        gradient_complex = (
            large_gradient_complex
            + metadata.density_scale * small_gradient_complex
        )
        magnitude = 2.0 * (
            raw_fields._pair_magnitude(gradient_large, large, occupations)
            + metadata.density_scale
            * raw_fields._pair_magnitude(gradient_small, small, occupations)
        )
        values[lo:hi] = density.rho_dirac
        gradients[lo:hi] = raw_fields._checked_real(
            gradient_complex,
            field_name="grad_rho_dirac",
            positive=False,
            magnitude=magnitude,
        )
    return values, gradients


def rho_schrodinger(mf, coords: np.ndarray) -> np.ndarray:
    """Evaluate canonical ``rho_schrodinger`` from a PySCF NR object.

    This adapter is the only layer permitted to select occupations from a
    PySCF mean-field object. The raw contraction always receives the selected
    ``mf.mo_occ`` values as explicit weights; no occupation factor is inferred.

    Parameters
    ----------
    mf : pyscf.scf.hf.RHF
        Converged 1c mean-field object.
    coords : np.ndarray
        Cartesian points, shape (npts, 3), Bohr.

    Returns
    -------
    np.ndarray
        ``rho_schrodinger`` values, shape ``(npts,)``.
    """
    mol = mf.mol
    occ = mf.mo_occ > 0
    c_occ = mf.mo_coeff[:, occ]
    n_occ = mf.mo_occ[occ]
    npts = coords.shape[0]
    vals = np.empty(npts)
    for lo in range(0, npts, CHUNK):
        hi = min(lo + CHUNK, npts)
        ao = mol.eval_gto("GTOval", coords[lo:hi])
        mo = ao @ c_occ
        vals[lo:hi] = raw_fields.evaluate_schrodinger_density(mo, n_occ)
    return vals


def phi_md(mf, coords: np.ndarray) -> np.ndarray:
    """Evaluate only the canonical modified-Dirac basin scalar."""
    values, _ = phi_md_gradient(mf, coords)
    return values


def rho_dirac(
    mf,
    coords: np.ndarray,
    *,
    small_basis_convention: SmallBasisConvention | str,
    light_speed: float | None = None,
    mass: float | None = None,
    external_small_scale: float | None = None,
) -> np.ndarray:
    """Evaluate only the canonical physical Dirac density."""
    return dirac_fields(
        mf,
        coords,
        small_basis_convention=small_basis_convention,
        light_speed=light_speed,
        mass=mass,
        external_small_scale=external_small_scale,
    ).rho_dirac


__all__ = [
    "CHUNK",
    "DiracFields",
    "SmallBasisConvention",
    "SmallBasisMetadata",
    "dirac_fields",
    "phi_md",
    "phi_md_from_dm",
    "phi_md_gradient",
    "rho_dirac_gradient",
    "rho_dirac",
    "rho_schrodinger",
]
