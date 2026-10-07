"""TASK-09 structural seeds and critical-point topology on analytic fields."""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto
from pyscf.data import radii as pyscf_radii

from paim4c import critical_points


EDGE = 2.0
TETRAHEDRON = (EDGE / (2.0 * np.sqrt(2.0))) * np.array(
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
)
_HEXAGON_ANGLES = np.pi / 6.0 + np.arange(6) * np.pi / 3.0
HEXAGON = EDGE * np.column_stack(
    (np.cos(_HEXAGON_ANGLES), np.sin(_HEXAGON_ANGLES), np.zeros(6))
)


def _fused_hexagons() -> np.ndarray:
    """Two 6-rings sharing the bond at x = EDGE * cos(30 degrees)."""
    mirror = HEXAGON.copy()
    mirror[:, 0] = 2.0 * EDGE * np.cos(np.pi / 6.0) - mirror[:, 0]
    return np.unique(np.round(np.vstack((HEXAGON, mirror)), 12), axis=0)


def test_structural_seeds_of_a_tetrahedron():
    seeds = critical_points.structural_seeds(TETRAHEDRON, np.ones(4))
    assert len(seeds.edges) == 6
    assert seeds.nuclei.shape == (4, 3)
    assert seeds.pairs.shape == (6, 3)
    assert seeds.triangles.shape == (4, 3)
    assert np.allclose(seeds.tetrahedra, [[0.0, 0.0, 0.0]])
    assert [len(cycle) for cycle in seeds.cycles] == [3, 3, 3]
    assert seeds.select().shape == (4 + 6 + 4 + 1 + 3, 3)
    assert seeds.select(("pairs",)).shape == (6, 3)


def test_cycle_basis_keeps_the_smallest_rings():
    fused = critical_points.structural_seeds(_fused_hexagons(), np.ones(10))
    assert len(fused.edges) == 11
    assert [len(cycle) for cycle in fused.cycles] == [6, 6]
    assert np.allclose(
        fused.rings, [[0.0, 0.0, 0.0], [2.0 * np.sqrt(3.0), 0.0, 0.0]]
    )
    assert fused.triangles.shape == fused.tetrahedra.shape == (0, 3)

    corners = 2.0 * np.array(
        [[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
        dtype=float,
    )
    cube = critical_points.structural_seeds(corners, np.ones(8))
    assert len(cube.edges) == 12
    assert [len(cycle) for cycle in cube.cycles] == [4] * 5

    small = critical_points.structural_seeds(
        corners, np.ones(8), max_ring_size=3
    )
    assert small.rings.shape == (0, 3)


def test_cutoff_graph_uses_scaled_radii():
    pair = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
    bonded = critical_points.structural_seeds(pair, np.ones(2), scale=1.3)
    assert bonded.edges == ((0, 1),)
    assert np.allclose(bonded.pairs, [[0.0, 0.0, 1.25]])
    apart = critical_points.structural_seeds(pair, np.ones(2), scale=1.2)
    assert apart.edges == ()
    assert apart.pairs.shape == (0, 3)


@pytest.mark.parametrize(
    ("coordinates", "radii", "options"),
    [
        (np.zeros((0, 3)), np.ones(0), {}),
        (np.zeros((2, 2)), np.ones(2), {}),
        (TETRAHEDRON, np.ones(3), {}),
        (TETRAHEDRON, -np.ones(4), {}),
        (TETRAHEDRON, np.ones(4), {"scale": 0.0}),
        (TETRAHEDRON, np.ones(4), {"max_ring_size": 8.0}),
    ],
)
def test_structural_seeds_reject_invalid_input(coordinates, radii, options):
    with pytest.raises(critical_points.CriticalPointError):
        critical_points.structural_seeds(coordinates, radii, **options)


def test_select_rejects_unknown_seed_kind():
    seeds = critical_points.structural_seeds(TETRAHEDRON, np.ones(4))
    with pytest.raises(critical_points.CriticalPointError, match="midpoint"):
        seeds.select(("pairs", "midpoint"))


def test_molecular_seeds_use_pyscf_covalent_radii_in_bohr():
    mol = gto.M(
        atom="O 0 0 0; H 0 1.43 1.11; H 0 -1.43 1.11",
        unit="Bohr",
        basis="sto-3g",
        verbose=0,
    )
    radii = critical_points.covalent_radii(mol)
    assert np.array_equal(radii, pyscf_radii.COVALENT[[8, 1, 1]])
    seeds = critical_points.molecular_structural_seeds(mol)
    assert seeds.edges == ((0, 1), (0, 2))
    assert np.allclose(seeds.nuclei, mol.atom_coords(unit="Bohr"))
