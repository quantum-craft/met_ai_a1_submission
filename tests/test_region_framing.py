"""Projection, real surface visibility and fallback checks without a running Kit instance."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fabclash import fab, shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
from framing import region_frame  # noqa: E402
from picking import first_hit  # noqa: E402


def region(mesh):
    vertices, faces = mesh
    return dict(mesh=dict(vertices_m=vertices.tolist(), triangles=faces.tolist()),
                point_m=vertices.mean(0).tolist())


def pair(size, *, container=False):
    model = fab.FabModel(keep_geometry=True)
    xf = shapes.xform([53., -15., .077], [.19, -.41, .73])
    shape = shapes.box(size)
    model.add_mesh("part1", shape)
    model.add_mesh("part2", shapes.box((8., 10., 6.)) if container else shape)
    a = model.place("part1", xf, fab.STRUCT)
    b = model.place("part2", xf, fab.TOOL)
    part = region(shapes.moved(shape, xf))
    return model, {a: xf, b: xf}, dict(a=a, b=b, complete=True, regions=[part])


def project(points, frame, aspect, ratio):
    eye, target, zoom, _ = frame
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    depth = (eye - points) @ back
    assert depth.min() >= .25 - 1.e-9
    ndc = ((points - eye) @ np.array([right, up]).T) * [1., aspect]
    return ndc * (2. * zoom / ratio) / depth[:, None]


@pytest.mark.parametrize("aspect, ratio", [(.54, 1.25), (1., .72), (2.3, .8)])
@pytest.mark.parametrize("size", [(1., .5, .03), (.005, .01, .006)])
def test_region_and_marker_fit_both_axes_even_for_a_vertical_previous_view(aspect, ratio, size):
    model, poses, row = pair(size)
    part = row["regions"][0]
    points = np.array(part["mesh"]["vertices_m"])
    center = np.array(part["point_m"])
    # A label need not be at the center of the bounding box.
    part["point_m"] = (.65 * points[0] + .35 * center).tolist()
    samples = np.vstack((points, part["point_m"]))
    spans = []
    for close in (False, True):
        frame = region_frame(model, poses, row, 0, aspect=aspect, fov_ratio=ratio,
                             previous=center + [0., 0., 2.], close=close)
        eye, aim, zoom, obscured = frame
        assert not obscured and .45 <= zoom <= 18.
        assert np.linalg.norm((eye - aim)[:2]) > 0.
        ndc = project(samples, frame, aspect, ratio)
        assert np.max(abs(ndc)) <= (.72 if close else .43) + 1.e-9
        spans.append(np.ptp(ndc, axis=0).max())
    assert .2 < spans[0] < spans[1]


def test_an_enclosing_source_triggers_hint_and_does_not_swallow_camera():
    model, poses, row = pair([.08, .07, .07], container=True)
    options = dict(aspect=.7, fov_ratio=1.)
    frame = region_frame(model, poses, row, 0, **options)
    eye, target, zoom, obscured = frame
    assert obscured and zoom > 1.
    for i, pose in poses.items():
        camera = (eye - pose[:3, 3]) @ pose[:3, :3]
        assert not model.meshes[model.mesh[i]].winding(camera[None, :])[0]
    visible = region_frame(model, poses, row, 0, **options, only=True)
    assert not visible[-1] and np.linalg.norm(visible[0] - target) < np.linalg.norm(eye - target)


@pytest.mark.parametrize("source", ["other", "context", "surface"])
def test_region_avoids_a_visible_obstacle_but_ignores_a_hidden_one(source):
    model, poses, row = pair([.35, .28, .22])
    options = dict(aspect=.64, fov_ratio=.95, only=source == "other")
    eye, aim, *_ = region_frame(model, poses, row, 0, **options)
    wall = shapes.box((.10, .10, .10), (eye + aim) / 2)
    assert first_hit(eye, aim-eye, *wall, limit=1.) is not None
    if source == "other":
        row["regions"].insert(0, region(wall))
    elif source == "surface":
        # Source meshes are local to their instance, unlike the overlap.
        local = shapes.moved(wall, np.linalg.inv(poses[row["a"]]))
        row["pair_surfaces"] = dict(a=region(local)["mesh"], b=None)
    else:
        low = np.array([wall[0].min(0)] * 3)
        high = np.array([wall[0].max(0)] * 3)
        view = SimpleNamespace(_box_lo=low, _box_hi=high, background_mode="context",
                               visible_body=lambda i: True)
        options["view"] = view
    i = int(source == "other")
    changed, target, _, hint = region_frame(model, poses, row, i, **options)
    assert not hint and first_hit(changed, aim-changed, *wall, limit=1.) is None
    np.testing.assert_allclose(target, aim)
    if source == "context":
        view.visible_body = lambda i: False
        np.testing.assert_allclose(region_frame(model, poses, row, i, **options)[0], eye)
    if source == "other":
        np.testing.assert_allclose(region_frame(model, poses, row, 0, **options)[1], wall[0].mean(0))


def test_looks_down_exposed_strip_between_rotated_instances_of_one_asset():
    model = fab.FabModel(keep_geometry=True)
    model.add_mesh("piece", shapes.box((1., 1., 1.)))
    origin = shapes.xform([3., 9., 10.], [0., 0., .67])
    poses = {}
    for x in (-.475, .475):
        pose = origin @ shapes.xform((x, 0., 0.))
        poses[model.place("piece", pose, fab.STRUCT)] = pose
    overlap = shapes.moved(shapes.box((.05, 1., 1.)), origin)
    row = dict(a=0, b=1, regions=[region(overlap)], complete=True)
    eye, _, _, hint = region_frame(model, poses, row, 0, aspect=.7, fov_ratio=1.)
    assert not hint
    ray = np.array(row["regions"][0]["point_m"]) - eye
    # First visible surface along the marker ray must be the overlap itself.
    depth = first_hit(eye, ray, *overlap)
    for pose in poses.values():
        body = shapes.moved(model.geometry["piece"], pose)
        assert first_hit(eye, ray, *body) == pytest.approx(depth)


def test_prefers_an_upright_view_but_can_look_up_under_an_overhang():
    model, poses, row = pair([.3, .3, .01])
    for pose in poses.values():
        pose[:3, :3] = np.eye(3)
    row["regions"] = [region(shapes.moved(model.geometry["part1"], poses[0]))]
    options = dict(aspect=.64, fov_ratio=1., previous=np.array([53., -15., -4.]))
    eye, target, *_ = region_frame(model, poses, row, 0, **options)
    assert eye[2] > target[2]
    # Horizontal canopy, visible in Context. Even a low-angle view from
    # above has to pass through it. The lower half-space is unobstructed.
    roof = shapes.box((10., 10., .02), target + [0., 0., .04])
    low = np.array([roof[0].min(0)] * 3)
    high = np.array([roof[0].max(0)] * 3)
    view = SimpleNamespace(_box_lo=low, _box_hi=high, background_mode="context",
                           visible_body=lambda i: True)
    below, _, _, hint = region_frame(model, poses, row, 0, view=view, **options)
    assert not hint and below[2] < target[2]


def test_no_synthetic_focus_for_missing_or_unverified_parts():
    model, poses, row = pair([.35, .28, .22])
    for invalid in (dict(row, regions=[]), dict(row, complete=False), dict(row, regions=[{}])):
        assert region_frame(model, poses, invalid, 0, aspect=1., fov_ratio=1.) is None
