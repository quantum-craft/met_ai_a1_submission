"""Gap camera geometry on synthetic pairs, independent of Kit and example IDs."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fabclash import shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
from framing import gap_frame  # noqa: E402
from picking import first_hit  # noqa: E402


def pair(gap, rotated=False):
    frame = shapes.xform((11., -4., 6.), (.3, -.4, .7) if rotated else (0., 0., 0.))
    unit = shapes.box((.4, .04, .04))
    model = SimpleNamespace(mesh=[0, 1], mesh_names=["a", "b"], geometry={"a": unit, "b": unit})
    poses = {i: frame @ shapes.xform((sign * (.2 + gap / 2), 0., 0.))
             for i, sign in enumerate((-1., 1.))}
    a, b = shapes.apply(frame, np.array([[-gap / 2, 0., 0.], [gap / 2, 0., 0.]]))
    return model, poses, a, b


def surroundings(model, poses, walls):
    meshes = [shapes.moved(model.geometry[model.mesh_names[i]], pose) for i, pose in poses.items()]
    lo = np.array([vertices.min(axis=0) for vertices, _ in meshes + walls])
    hi = np.array([vertices.max(axis=0) for vertices, _ in meshes + walls])
    return SimpleNamespace(_box_lo=lo, _box_hi=hi, _low_z=lo[:, 2], cut_height=None,
                           _volumes=False, _volume_ids=set())


@pytest.mark.parametrize("aspect", [.64, 2.])
@pytest.mark.parametrize("gap", [.01, 1.e-8])
def test_rotated_pair_broadside_lens_and_near_plane(aspect, gap):
    model, poses, a, b = pair(gap, rotated=True)
    midpoint = (a + b) / 2
    spans = []
    for close in (False, True):
        eye, target, zoom = gap_frame(model, poses, a, b, aspect=aspect, fov_ratio=1.,
                                      previous=midpoint, close=close)
        np.testing.assert_allclose(target, midpoint)
        distance = np.linalg.norm(eye - target)
        assert distance >= .25 - 1.e-12 and 1. <= zoom <= 18.
        assert abs((eye - target) @ ((b - a) / gap)) < 1.e-10
        assert np.linalg.norm((eye - target)[:2]) > 0.
        # Projected length as a fraction of the narrower viewport dimension.
        spans.append(gap * max(1., aspect) * zoom / distance)
    if gap == .01:
        assert .1 < spans[0] < spans[1] < .8
    else:
        assert zoom == 18. and 0. < spans[1] < .001


def test_zero_gap_defers_to_standard_framing():
    assert gap_frame(*pair(0.), aspect=1., fov_ratio=1.) is None


@pytest.mark.parametrize("attached", [False, True])
def test_avoids_obstruction_on_nominal_sightline(attached):
    model, poses, a, b = pair(.01, rotated=True)

    def frame(view=None):
        return gap_frame(model, poses, a, b, aspect=1., fov_ratio=1., view=view)

    nominal, mid, _ = frame()
    wall = shapes.box((.04, .04, .04), (nominal + mid) / 2)
    assert first_hit(nominal, mid - nominal, *wall, limit=1.) is not None
    if attached:
        # A protrusion in the first object's local mesh cannot be discovered
        # by a test against surrounding boxes. It must use the rotated pose.
        local = shapes.moved(wall, np.linalg.inv(poses[0]))
        model.geometry["a"] = shapes.merge([model.geometry["a"], local])
        view = None
    else:
        view = surroundings(model, poses, [wall])
    eye, target, _ = frame(view)
    np.testing.assert_allclose(target, mid)
    for point in (a, b, mid):
        assert first_hit(eye, point - eye, *wall, limit=1.) is None
    if not attached:
        view.cut_height = view._low_z[2]
        np.testing.assert_allclose(frame(view)[0], nominal)
        view.cut_height = None
        view._volume_ids.add(2)
        np.testing.assert_allclose(frame(view)[0], nominal)


def test_moves_inside_room_when_all_nominal_directions_are_blocked():
    model, poses, a, b = pair(.3)
    options = dict(aspect=1., fov_ratio=1., close=False)
    nominal, mid, _ = gap_frame(model, poses, a, b, **options)
    radius = np.linalg.norm(nominal - mid)
    walls = []
    # Enclose the plane perpendicular to this X-axis measurement. Even a
    # diagonal ray at the nominal distance puts the camera outside the room.
    for axis in (1, 2):
        size = np.full(3, 3. * radius)
        size[axis] = .01
        for sign in (-1., 1.):
            walls.append(shapes.box(size, mid + sign * .425 * radius * np.eye(3)[axis]))
    view = surroundings(model, poses, walls)
    eye, target, _ = gap_frame(model, poses, a, b, view=view, **options)
    np.testing.assert_allclose(target, mid)
    assert np.max(np.abs(eye - mid)) < .425 * radius - .005
    assert np.linalg.norm(eye - mid) >= .25
    assert view.cut_height is None
