"""Relativistic QTAIM scalar fields and basin populations.

The public API provides the modified-Dirac basin field ``phi_md``, the
four-component density ``rho_dirac``, the nonrelativistic density
``rho_schrodinger``, provenance-aware artifacts, basin construction, critical
points, and population analysis. Scientific definitions and conventions are
documented in the repository README.
"""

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
from paim4c.fields import phi_md, rho_dirac, rho_schrodinger
from paim4c.provenance import WavefunctionRecord

__all__ = [
    "audit_fields",
    "basins",
    "cube",
    "critical_points",
    "dhf",
    "fields",
    "grid",
    "phi_md",
    "populations",
    "provenance",
    "raw_fields",
    "rho_dirac",
    "rho_schrodinger",
    "WavefunctionRecord",
]
__version__ = "0.1.0"
