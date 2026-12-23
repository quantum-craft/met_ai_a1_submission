"""Drag constraints without a Kit dependency."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
from gizmo_math import intersect  # noqa: E402


@pytest.mark.parametrize("axis,grab,delta", [
    ("X", [.7, 0, 0], [-1.3, 0, 0]),
    ("Y", [0, .7, 0], [0, 3.4, 0]),
    ("Z", [0, 0, .7], [0, 0, -.4]),
    ("XY", [.3, .3, 0], [1.2, -2.3, 0]),
])
def test_view_and_grab_are_not_part_of_the_displacement(axis, grab, delta):
    anchor = np.array([132.507, 75.25, 23.1001])
    eye = anchor + [3., -6., 4.]
    start = anchor + grab
    before = intersect(axis, anchor, eye, start - eye)
    after = intersect(axis, anchor, eye, (start + delta - eye) * 7)
    np.testing.assert_allclose(after - before, delta, atol=1e-12)
    np.testing.assert_allclose(before, start, atol=1e-12)


def test_skew_ray_uses_closest_approach_without_lateral_drift():
    point = intersect("X", (0, 0, 0), (2, -5, .3), (1, 1, 0))
    np.testing.assert_allclose(point, (7, 0, 0), atol=1e-12)


@pytest.mark.parametrize("axis,direction", [
    ("X", (1, 0, 0)), ("Z", (0.001, 0, -1)), ("Y", (0, -1, .02)),
    ("XY", (1, 1, 0)), ("XY", (1, -1, .001)),
    ("X", (0, 0, 0)), ("X", (1, np.nan, 0)), ("XY", (0, 0, np.inf)),
    ("X", (0, 0, 1)), ("XY", (0, 0, 1)),
])
def test_unstable_and_behind_camera_rays_are_ignored(axis, direction):
    assert intersect(axis, (0, 0, 0), (0, 0, 1), direction) is None
