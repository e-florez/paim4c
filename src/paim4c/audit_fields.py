"""Noncanonical field variants retained only for PAIM4 auditing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paim4c import fields, provenance, raw_fields


@dataclass(slots=True, frozen=True)
class AuditFields:
    """Published/legacy variants excluded from the primary result object."""

    phi_paim4: np.ndarray
    rho_ss_nospin: np.ndarray
    small_basis: raw_fields.SmallBasisMetadata
    provenance: provenance.WavefunctionRecord


def evaluate_paim4_audit_fields(
    mf,
    coords: np.ndarray,
    *,
    small_basis_convention: raw_fields.SmallBasisConvention | str,
    light_speed: float | None = None,
    mass: float | None = None,
    external_small_scale: float | None = None,
) -> AuditFields:
    """Evaluate the two known PAIM4 implementation variants.

    ``phi_paim4`` uses the deviant ``{LL, LPhi, -PhiPhi}`` block set.
    ``rho_ss_nospin`` omits the Pauli spin cross term. They are diagnostic
    quantities and are intentionally unavailable from ``fields.DiracFields``.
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
    cl, cs, occupations = fields._occupied_coefficients(mf)
    npts = coords.shape[0]
    phi_paim4 = np.empty(npts)
    rho_ss_nospin = np.empty(npts)

    for lo in range(0, npts, fields.CHUNK):
        hi = min(lo + fields.CHUNK, npts)
        block = coords[lo:hi]
        ao_l = mf.mol.eval_gto("GTOval_spinor", block)
        ao_ip = mf.mol.eval_gto("GTOval_ip_spinor", block)
        psi_l = np.einsum("sgm,mi->sgi", ao_l, cl, optimize=True)
        pseudo_large = np.einsum("sgm,mi->sgi", ao_l, cs, optimize=True)
        raw_large = psi_l.transpose(1, 2, 0)
        raw_phi = pseudo_large.transpose(1, 2, 0)
        phi_md, _ = raw_fields.evaluate_phi_md(raw_large, raw_phi, occupations)
        rho_large = raw_fields.evaluate_schrodinger_density(
            raw_large, occupations
        )
        rho_phi = raw_fields.evaluate_schrodinger_density(raw_phi, occupations)
        cross = 0.5 * (phi_md + rho_phi)
        phi_paim4[lo:hi] = rho_large + cross - rho_phi

        gradient_phi = np.einsum("skgm,mi->skgi", ao_ip, cs, optimize=True)
        raw_gradient = gradient_phi.transpose(2, 3, 0, 1)
        if metadata.convention is raw_fields.SmallBasisConvention.PHYSICAL:
            raw_gradient = raw_gradient / (2.0 * resolved_mass * c)
        unscaled_density = raw_fields.evaluate_schrodinger_density(
            raw_gradient, occupations
        )
        rho_ss_nospin[lo:hi] = metadata.density_scale * unscaled_density

    return AuditFields(
        phi_paim4=phi_paim4,
        rho_ss_nospin=rho_ss_nospin,
        small_basis=metadata,
        provenance=record,
    )


def phi_paim4_gradient(
    mf, coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """PAIM4's noncanonical basin scalar and its analytic gradient.

    This function is deliberately confined to the audit namespace. It exists
    so PR13 compares independently refined continuous fields rather than
    finite differences of a shared cube.
    """
    _, _, _ = provenance.resolve_evaluation_constants(
        mf, light_speed=None, mass=None
    )
    cl, cs, occupations = fields._occupied_coefficients(mf)
    values = np.empty(coords.shape[0])
    gradients = np.empty((coords.shape[0], 3))
    for lo in range(0, coords.shape[0], fields.CHUNK):
        hi = min(lo + fields.CHUNK, coords.shape[0])
        block = coords[lo:hi]
        ao_l = mf.mol.eval_gto("GTOval_spinor", block)
        ao_ip = mf.mol.eval_gto("GTOval_ip_spinor", block)
        large = np.einsum("sgm,mi->sgi", ao_l, cl, optimize=True).transpose(
            1, 2, 0
        )
        pseudo = np.einsum("sgm,mi->sgi", ao_l, cs, optimize=True).transpose(
            1, 2, 0
        )
        gradient_large = np.einsum(
            "skgm,mi->skgi", ao_ip, cl, optimize=True
        ).transpose(2, 1, 3, 0)
        gradient_pseudo = np.einsum(
            "skgm,mi->skgi", ao_ip, cs, optimize=True
        ).transpose(2, 1, 3, 0)

        rho_large = raw_fields.evaluate_schrodinger_density(large, occupations)
        rho_pseudo = raw_fields.evaluate_schrodinger_density(
            pseudo, occupations
        )
        cross_complex = np.einsum(
            "gis,gis,i->g",
            large.conj(),
            pseudo,
            occupations,
            optimize=True,
        )
        cross = raw_fields._checked_real(
            0.5 * (cross_complex + cross_complex.conj()),
            field_name="phi_paim4_cross",
            positive=False,
        )
        values[lo:hi] = rho_large + cross - rho_pseudo

        gradient_complex = (
            np.einsum(
                "gais,gis,i->ga",
                gradient_large.conj(),
                large,
                occupations,
                optimize=True,
            )
            + np.einsum(
                "gis,gais,i->ga",
                large.conj(),
                gradient_large,
                occupations,
                optimize=True,
            )
            + 0.5
            * (
                np.einsum(
                    "gais,gis,i->ga",
                    gradient_large.conj(),
                    pseudo,
                    occupations,
                    optimize=True,
                )
                + np.einsum(
                    "gis,gais,i->ga",
                    large.conj(),
                    gradient_pseudo,
                    occupations,
                    optimize=True,
                )
                + np.einsum(
                    "gais,gis,i->ga",
                    gradient_pseudo.conj(),
                    large,
                    occupations,
                    optimize=True,
                )
                + np.einsum(
                    "gis,gais,i->ga",
                    pseudo.conj(),
                    gradient_large,
                    occupations,
                    optimize=True,
                )
            )
            - np.einsum(
                "gais,gis,i->ga",
                gradient_pseudo.conj(),
                pseudo,
                occupations,
                optimize=True,
            )
            - np.einsum(
                "gis,gais,i->ga",
                pseudo.conj(),
                gradient_pseudo,
                occupations,
                optimize=True,
            )
        )
        # The 1/2-weighted cross pairs contribute once, the others twice.
        magnitude = (
            2.0
            * raw_fields._pair_magnitude(gradient_large, large, occupations)
            + raw_fields._pair_magnitude(gradient_large, pseudo, occupations)
            + raw_fields._pair_magnitude(gradient_pseudo, large, occupations)
            + 2.0
            * raw_fields._pair_magnitude(gradient_pseudo, pseudo, occupations)
        )
        gradients[lo:hi] = raw_fields._checked_real(
            gradient_complex,
            field_name="grad_phi_paim4",
            positive=False,
            magnitude=magnitude,
        )
    return values, gradients


__all__ = [
    "AuditFields",
    "evaluate_paim4_audit_fields",
    "phi_paim4_gradient",
]
