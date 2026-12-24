"""Finder camera geometry. These tests do not need a running Kit application."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
from framing import locate_view  # noqa: E402


def locate(boxes, i=0, aspect=.64, fov_ratio=1., **kwargs):
    low, high = np.asarray(boxes, dtype=float).transpose(1, 0, 2)
    return locate_view(low, high, i, aspect=aspect, fov_ratio=fov_ratio, **kwargs)


OBJECT = [[-1, -1, 0], [1, 1, 2]]


@pytest.mark.parametrize("aspect", [.64, 1., 2.5])
def test_fits_a_translated_object_in_both_planes(aspect):
    offset = np.array([1234., -40., 72.])
    boxes = [OBJECT, OBJECT + offset]
    eye, target, mode, cut = locate(boxes, 1, aspect=aspect, cut=90.)
    assert mode == "context" and cut == 90.
    np.testing.assert_allclose(target, offset + [0., 0., 1.])
    half_fov = np.arctan(.5 / max(1., aspect))
    assert np.linalg.norm(eye - target) * np.sin(half_fov) > np.sqrt(3.)


def test_changes_azimuth_then_elevation_before_changing_cut():
    eye, target, *_ = locate([OBJECT])
    wall = [eye - .1, eye + .1]
    moved, _, mode, cut = locate([OBJECT, wall])
    assert mode == "context" and cut is None
    assert np.linalg.norm(eye - moved) > 1.
    roof = [[-99, -99, 3], [99, 99, 3.1]]
    lower, _, mode, cut = locate([OBJECT, roof])
    assert mode == "context" and cut is None
    assert target[2] < lower[2] < 3. < eye[2]


def test_uses_temporary_cut_when_roof_blocks_every_elevation():
    roof = [[-99, -99, 2], [99, 99, 2.1]]
    for previous in (None, -1., 5.):
        _, _, mode, cut = locate([OBJECT, roof], cut=previous)
        assert (mode, cut) == ("cut", 2.)
    # The user's existing cut already exposes this object.
    _, _, mode, cut = locate([OBJECT, roof], cut=1.8)
    assert (mode, cut) == ("context", 1.8)


def test_enclosed_target_is_isolated_unless_obstacle_was_already_hidden():
    enclosure = [[-3, -3, -3], [3, 3, 3]]
    boxes = [enclosure, OBJECT]
    _, _, mode, cut = locate(boxes, 1, cut=8.)
    assert (mode, cut) == ("isolated", 8.)
    _, _, mode, cut = locate(boxes, 1, cut=8., hidden={0})
    assert (mode, cut) == ("context", 8.)
