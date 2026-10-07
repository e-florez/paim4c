"""TASK-09 structural seeds and critical-point topology on analytic fields."""

from __future__ import annotations

import numpy as np
import pytest
from pyscf import gto
from pyscf.data import radii as pyscf_radii

from paim4c import critical_points, grid


EDGE = 2.0
TETRAHEDRON = (EDGE / (2.0 * np.sqrt(2.0))) * np.array(
    [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]
)
TRIANGLE = (EDGE / np.sqrt(3.0)) * np.array(
    [[1.0, 0.0, 0.0], [-0.5, np.sqrt(0.75), 0.0], [-0.5, -np.sqrt(0.75), 0.0]]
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


def _promolecule(centres, alpha_d2, sign=1.0):
    """``sign * sum exp(-alpha |r - R_i|^2)``, ``alpha = alpha_d2 / d^2``."""
    alpha = alpha_d2 / EDGE**2

    def field(points):
        values = np.zeros(len(points))
        gradients = np.zeros_like(points)
        for centre in centres:
            offset = points - centre
            decay = np.exp(-alpha * np.sum(offset**2, axis=1))
            values += decay
            gradients += (-2.0 * alpha * decay)[:, None] * offset
        return sign * values, sign * gradients

    return field


def _topology(centres, alpha_d2, **options):
    field = _promolecule(centres, alpha_d2)
    options.setdefault("support", lambda points: field(points)[0])
    return critical_points.critical_point_topology(
        field, centres, np.ones(len(centres)), **options
    )


def _of_type(topology, classification):
    return np.array(
        [
            point.coordinates
            for point in topology.points
            if point.classification == classification
        ]
    ).reshape(-1, 3)


def _assert_satisfied(topology, counts):
    assert tuple(topology.counts) == counts
    assert topology.poincare_hopf == 1
    assert topology.poincare_hopf_target == 1
    assert topology.poincare_hopf_satisfied
    assert topology.boundary_inward_fraction == 1.0
    assert topology.degenerate == ()
    assert topology.suspect == ()
    assert topology.failed_seeds == ()


@pytest.mark.parametrize("alpha_d2", [8.0, 10.0, 12.0])
def test_tetrahedron_promolecule_has_full_topology(alpha_d2):
    topology = _topology(TETRAHEDRON, alpha_d2)
    _assert_satisfied(topology, (4, 6, 4, 1))
    assert np.linalg.norm(_of_type(topology, "cage_(3,+3)")) <= 1e-8
    # Each ring point lies on the axis through the centroid and the centre
    # of a face, opposite the vertex not in that face.
    for ring in _of_type(topology, "ring_(3,+1)"):
        opposite = TETRAHEDRON[np.argmin(TETRAHEDRON @ ring)]
        assert np.linalg.norm(np.cross(ring, opposite)) <= 1e-8
    # Nuclear maxima are refined, not snapped to the nuclei.
    assert np.all(topology.nuclear_displacements > 0.0)
    assert np.all(topology.nuclear_displacements < 0.01)


@pytest.mark.parametrize("alpha_d2", [8.0, 10.0, 12.0])
def test_triangle_promolecule_has_ring_at_centroid(alpha_d2):
    topology = _topology(TRIANGLE, alpha_d2)
    _assert_satisfied(topology, (3, 3, 1, 0))
    assert np.linalg.norm(_of_type(topology, "ring_(3,+1)")) <= 1e-8


@pytest.mark.parametrize(
    ("centres", "alpha_d2"), [(TETRAHEDRON, 4.0), (TRIANGLE, 3.0)]
)
def test_threshold_centre_is_degenerate_and_check_fails(centres, alpha_d2):
    # At alpha d^2 = 4 (tetrahedron) and 3 (triangle) the centroid Hessian
    # has analytically zero eigenvalues, so the centre is located only to
    # about the step tolerance.
    topology = _topology(centres, alpha_d2)
    centre = [
        topology.points[index]
        for index in topology.degenerate
        if np.linalg.norm(topology.points[index].coordinates) <= 1e-6
    ]
    assert len(centre) == 1
    assert centre[0].classification.startswith("degenerate")
    assert topology.poincare_hopf_target == 1
    assert not topology.poincare_hopf_satisfied


def test_pair_seeds_alone_miss_the_tetrahedron_rings():
    topology = _topology(TETRAHEDRON, 10.0, seed_kinds=("nuclei", "pairs"))
    assert topology.counts.r == 0
    assert topology.poincare_hopf != 1
    assert not topology.poincare_hopf_satisfied


def test_fused_ring_points_need_the_cycle_basis_seeds():
    centres = _fused_hexagons()
    with_rings = _topology(centres, 8.0)
    _assert_satisfied(with_rings, (10, 11, 2, 0))
    assert np.allclose(
        _of_type(with_rings, "ring_(3,+1)"),
        [[0.0, 0.0, 0.0], [2.0 * np.sqrt(3.0), 0.0, 0.0]],
        atol=1e-8,
    )
    without_rings = _topology(
        centres, 8.0, seed_kinds=("nuclei", "pairs", "triangles", "tetrahedra")
    )
    assert tuple(without_rings.counts) == (10, 11, 0, 0)
    assert not without_rings.poincare_hopf_satisfied


def test_grid_sweep_adds_no_critical_point():
    structural = _topology(TETRAHEDRON, 10.0)
    lattice = grid.CubeGrid(
        origin=np.full(3, -1.5), step=np.full(3, 0.1), shape=(31, 31, 31)
    )
    _, gradients = _promolecule(TETRAHEDRON, 10.0)(lattice.points())
    extra = critical_points.grid_candidate_seeds(lattice, gradients)
    assert len(extra) > 15
    swept = _topology(TETRAHEDRON, 10.0, extra_seeds=extra)
    assert [point.classification for point in swept.points] == [
        point.classification for point in structural.points
    ]
    for before, after in zip(structural.points, swept.points):
        assert np.linalg.norm(before.coordinates - after.coordinates) <= 1e-6


def test_field_approaching_zero_from_below_has_target_minus_one():
    field = _promolecule(TETRAHEDRON, 10.0, sign=-1.0)
    topology = critical_points.critical_point_topology(
        field, TETRAHEDRON, np.ones(4), support=None
    )
    assert topology.boundary_inward_fraction == 0.0
    assert topology.poincare_hopf_target == -1
    assert tuple(topology.counts) == (1, 4, 6, 4)
    assert topology.poincare_hopf == -1
    assert topology.poincare_hopf_satisfied
    assert np.all(np.isnan(topology.nuclear_displacements))


def test_mixed_boundary_has_no_target():
    promolecule = _promolecule(TETRAHEDRON, 10.0)

    def tilted(points):
        values, gradients = promolecule(points)
        return values + 1e-3 * points[:, 0], gradients + [1e-3, 0.0, 0.0]

    topology = critical_points.critical_point_topology(
        tilted,
        TETRAHEDRON,
        np.ones(4),
        support=lambda points: promolecule(points)[0],
    )
    assert 0.0 < topology.boundary_inward_fraction < 1.0
    assert topology.poincare_hopf_target is None
    assert not topology.poincare_hopf_satisfied


def test_failed_seeds_are_recorded_not_raised():
    topology = _topology(
        TETRAHEDRON, 10.0, extra_seeds=np.array([[0.0, 0.0, 3.5]])
    )
    assert tuple(topology.counts) == (4, 6, 4, 1)
    assert topology.poincare_hopf_satisfied
    (failure,) = topology.failed_seeds
    assert isinstance(failure, critical_points.SeedFailure)
    assert np.array_equal(failure.seed, [0.0, 0.0, 3.5])
    assert failure.kind == "below_support_floor"
    assert "floor" in failure.message
    assert failure.benign
    assert topology.refinement_failures == ()


def _slater_diatomic(points):
    values = np.zeros(len(points))
    gradients = np.zeros_like(points)
    for centre in ([0.0, 0.0, 0.0], [0.0, 0.0, 1.4]):
        offset = points - np.asarray(centre)
        distance = np.sqrt(np.sum(offset**2, axis=1) + 1e-2)
        decay = np.exp(-2.5 * distance)
        values += decay
        gradients += (-2.5 * decay / distance)[:, None] * offset
    return values, gradients


def test_seed_leaving_the_box_is_a_benign_failure():
    # An exponential tail keeps a 0.4 bohr Newton step, so without a floor
    # this seed walks out of the default box, like the molecular-centroid
    # seed of H2O.
    topology = critical_points.critical_point_topology(
        _slater_diatomic,
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]]),
        np.ones(2),
        support=None,
        extra_seeds=np.array([[0.0, 0.0, 1.9]]),
    )
    assert tuple(topology.counts) == (2, 1, 0, 0)
    assert topology.poincare_hopf_satisfied
    (failure,) = topology.failed_seeds
    assert failure.kind == "left_bounds"
    assert failure.benign
    assert topology.refinement_failures == ()


def test_iteration_limit_failures_are_refinement_failures():
    topology = _topology(TETRAHEDRON, 10.0, max_iterations=2)
    failures = topology.refinement_failures
    assert failures == topology.failed_seeds
    assert {failure.kind for failure in failures} == {"max_iterations"}
    assert not any(failure.benign for failure in failures)
    # The face-centroid seeds need three steps to reach the ring points.
    faces = critical_points.structural_seeds(TETRAHEDRON, np.ones(4)).triangles
    failed = np.array([failure.seed for failure in failures])
    assert np.allclose(
        failed[np.lexsort(failed.T)], faces[np.lexsort(faces.T)]
    )
    assert topology.counts.r == 0
    assert not topology.poincare_hopf_satisfied


def test_support_must_be_explicit():
    field = _promolecule(TETRAHEDRON, 10.0)
    with pytest.raises(TypeError, match="support"):
        critical_points.critical_point_topology(field, TETRAHEDRON, np.ones(4))


@pytest.mark.parametrize(
    "options",
    [
        {"merge_radius": 2e-4},
        {"merge_radius": 0.0},
        {"suspect_radius": 1e-5},
        {"nuclear_trust_radius": 0.0},
        {"boundary_samples": 0},
        {"max_rounds": 0},
        {"seed_kinds": ("pairs", "midpoints")},
        {"extra_seeds": np.zeros(3)},
    ],
)
def test_topology_rejects_invalid_options(options):
    with pytest.raises(critical_points.CriticalPointError):
        _topology(TETRAHEDRON, 10.0, **options)


def test_field_error_near_one_nucleus_is_one_refinement_failure():
    promolecule = _promolecule(TETRAHEDRON, 10.0)

    def fragile(points):
        near = np.linalg.norm(points - TETRAHEDRON[0], axis=1) < 0.05
        if np.any(near):
            raise ValueError("imaginary residual exceeds the mixed tolerance")
        return promolecule(points)

    topology = critical_points.critical_point_topology(
        fragile,
        TETRAHEDRON,
        np.ones(4),
        support=lambda points: promolecule(points)[0],
    )
    (failure,) = topology.failed_seeds
    assert failure.kind == "invalid_field"
    assert not failure.benign
    assert topology.refinement_failures == (failure,)
    assert np.array_equal(failure.seed, TETRAHEDRON[0])
    assert "field raised ValueError" in failure.message
    # The other three maxima and every bond, ring and cage are still found.
    assert tuple(topology.counts) == (3, 6, 4, 1)
    assert not topology.poincare_hopf_satisfied
    assert np.isnan(topology.nuclear_displacements[0])
    assert np.all(np.isfinite(topology.nuclear_displacements[1:]))
