"""Rectangular grids for cube-file scalar fields."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True, frozen=True)
class CubeGrid:
    """Axis-aligned uniform grid.

    Attributes
    ----------
    origin : np.ndarray
        Corner point, shape (3,), Bohr.
    step : np.ndarray
        Grid spacing per axis, shape (3,), Bohr.
    shape : tuple[int, int, int]
        Number of points per axis.
    """

    origin: np.ndarray
    step: np.ndarray
    shape: tuple[int, int, int]

    @classmethod
    def around(
        cls,
        coords: np.ndarray,
        margin: float = 4.0,
        spacing: float = 0.2,
        align: np.ndarray | None = None,
    ) -> "CubeGrid":
        """Build a grid enclosing points with a margin.

        Parameters
        ----------
        coords : np.ndarray
            Atomic positions, shape (natm, 3), Bohr.
        margin : float
            Padding beyond the extremal atoms, Bohr.
        spacing : float
            Target grid spacing, Bohr.
        align : np.ndarray, optional
            A point (e.g. a nucleus) to place exactly on the lattice;
            sharpens cusp representation for off-grid nuclei.

        Returns
        -------
        CubeGrid
            The enclosing grid.
        """
        lo = coords.min(axis=0) - margin
        hi = coords.max(axis=0) + margin
        if align is not None:
            lo = align - spacing * np.ceil((align - lo) / spacing)
        shape = (
            int(np.ceil((hi[0] - lo[0]) / spacing)) + 1,
            int(np.ceil((hi[1] - lo[1]) / spacing)) + 1,
            int(np.ceil((hi[2] - lo[2]) / spacing)) + 1,
        )
        return cls(origin=lo, step=np.full(3, spacing), shape=shape)

    @property
    def npts(self) -> int:
        """Total number of grid points."""
        nx, ny, nz = self.shape
        return nx * ny * nz

    @property
    def volume_element(self) -> float:
        """Volume per grid point, Bohr^3."""
        return float(np.prod(self.step))

    def points(self) -> np.ndarray:
        """All grid points in C (z-fastest) order, shape (npts, 3)."""
        axes = [
            self.origin[k] + self.step[k] * np.arange(self.shape[k])
            for k in range(3)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)
