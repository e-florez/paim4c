"""TASK-09 guards on critical-point refinement and classification."""

from __future__ import annotations

import numpy as np

from paim4c import critical_points


def _bond(points):
    values = -(points[:, 0] ** 2) - points[:, 1] ** 2 + points[:, 2] ** 2
    gradients = np.column_stack(
        (-2.0 * points[:, 0], -2.0 * points[:, 1], 2.0 * points[:, 2])
    )
    return values, gradients


def test_axis_routines_leave_caller_direction_unchanged():
    direction = np.array([0.0, 0.0, 2.0])
    brackets = critical_points.find_axis_brackets(
        _bond, np.zeros(3), direction, (-0.2, 0.3), samples=8
    )
    assert direction.tolist() == [0.0, 0.0, 2.0]

    record = critical_points.refine_axis_root(
        _bond, np.zeros(3), direction, brackets[0]
    )
    assert direction.tolist() == [0.0, 0.0, 2.0]
    assert record.classification == "bond_(3,-1)"
