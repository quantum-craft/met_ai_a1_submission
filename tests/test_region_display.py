"""Validate the geometry behind region selection without an Isaac Sim window."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import fabclash as fc
from fabclash import shapes, solids
from test_ghost import INTERVIEW, scene, visible
from test_interference import pair


def nested():
    # One of the smaller regions is entirely inside the box of the largest
    # while lying in its hole. Two equal volumes exercise the sorting tie.
    ring = shapes.plate_with_holes(-2, 2, -2, 2, -.5, .5, [(-.75, .75, -.75, .75)])
    pieces = shapes.merge([shapes.box(center=(-3, 0, 0)), shapes.box(), ring])
    pose = shapes.xform((3e5, -5e5, 7e5), (.3, -.5, .8))
    return pair(pieces, shapes.box((10, 10, 10)), assembly_meshes=[0], transform=pose)


@pytest.mark.parametrize("ids", [(0, 1), (1, 0)])
def test_verified_shells_with_overlapping_boxes_and_far_rotated_pose(ids):
    sn = nested()
    summary = fc.measure_interference(sn, *ids, abs_tol_m=1e-7)
    assert "intersection_mesh" not in summary and "pair_surfaces" not in summary
    assert not any("mesh" in part for part in summary["regions"])
    row = fc.measure_interference(sn, *ids, include_mesh=True, abs_tol_m=1e-7)
    json.dumps(row, allow_nan=False)
    parts = row["regions"]
    assert [part["overlap_m3"] for part in parts] == pytest.approx([13.75, 1., 1.])
    assert parts[1]["point_m"] < parts[2]["point_m"]
    mesh = row["intersection_mesh"]
    v, t = np.asarray(mesh["vertices_m"]), np.asarray(mesh["triangles"])
    nv = nt = 0
    for i, region in enumerate(parts):
        assert region["region_id"] == i
        assert {k: val for k, val in region.items() if k != "mesh"} == summary["regions"][i]
        vertices = np.asarray(region["mesh"]["vertices_m"])
        faces = np.asarray(region["mesh"]["triangles"])
        np.testing.assert_array_equal(v[nv:nv+len(vertices)], vertices)
        np.testing.assert_array_equal(t[nt:nt+len(faces)], faces + nv)
        local = vertices - np.asarray(region["point_m"])
        assert shapes.signed_volume(local, faces) == pytest.approx(region["overlap_m3"])
        assert fc.Mesh(local, faces).winding(np.zeros((1, 3)))[0] > 0
        nv += len(vertices)
        nt += len(faces)
    assert (nv, nt) == (len(v), len(t))


def test_same_asset_exposed_surfaces_exclude_cut_caps_and_coplanar_faces():
    s = fc.Scene()
    asset = s.add_mesh(fc.Mesh(*shapes.box()))
    for i in range(2):
        s.add_instance(asset, shapes.xform((i * .5, 0, 0)), i)
    row = fc.measure_interference(fc.measurement_snapshot(s), 0, 1, include_mesh=True)
    for side, sign in (("a", -1.), ("b", 1.)):
        data = row["pair_surfaces"][side]
        xyz = np.asarray(data["vertices_m"])[data["triangles"]]
        assert np.all(xyz[:, :, 0] * sign >= 0.)
        assert np.all(xyz[:, :, 0].mean(axis=1) * sign > 0.)  # no plane at the cut
        normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        assert np.linalg.norm(normals, axis=1).sum() * .5 == pytest.approx(3.)
    identical = fc.measure_interference(pair(), 0, 1, include_mesh=True)
    assert identical["pair_surfaces"] == dict(a=None, b=None)


def test_display_failure_preserves_measurement_and_full_red_mesh(monkeypatch):
    def fail(*args):
        raise solids.Unresolved("no_provenance")
    monkeypatch.setattr(solids, "_outer_surface", fail)
    row = fc.measure_interference(pair(x=.25), 0, 1, include_mesh=True)
    assert row["complete"] and row["verdict"] == "BLOCKED"
    assert row["display_issue"] == "original_surfaces" and "pair_surfaces" not in row
    assert row["overlap_m3"] == pytest.approx(.75)
    assert row["regions"][0]["mesh"] == row["intersection_mesh"]


def test_unassigned_cavity_has_total_but_no_selectable_region(monkeypatch):
    sn = pair(x=.5)
    for i in range(2):
        solids.solid_asset(sn, i)
    md = solids._backend()
    # Simulate a backend reporting a negative cavity wall separately.
    wall = SimpleNamespace(volume=lambda: -1., status=lambda: md.Error.NoError)
    monkeypatch.setattr(md.Manifold, "decompose", lambda self: [wall])
    row = fc.measure_interference(sn, 0, 1, include_mesh=True)
    assert row["verdict"] == "REVIEW" and row["region_issue"] == "unassigned_cavity"
    assert row["overlap_m3"] == pytest.approx(.5) and row["regions"] == []
    assert "intersection_mesh" not in row and "pair_surfaces" not in row
    monkeypatch.syspath_prepend(str(INTERVIEW))
    import presentation
    card = presentation.evidence_card(row)
    assert card["status"] == "REVIEW" and card["metric"] == "500.000 L"
    assert "cavity" in card["note"] and not card["location"]
    assert "500.000 L" in presentation.detail_text(row)
    assert presentation.camera_for(row) is None


def test_material_subsets_follow_region_and_ghost_without_duplicate_red_faces(scene):
    from pxr import Usd, UsdGeom, UsdShade
    view, _ = scene
    sn = nested()
    row = fc.measure_interference(sn, 0, 1, abs_tol_m=1e-7, include_mesh=True)
    poses = {i: sn._scene.transform(i) for i in (0, 1)}
    data = row["intersection_mesh"]
    t = np.asarray(data["triangles"])
    v = np.asarray(data["vertices_m"])
    view.set_background("ghost", .08)
    for i, region in enumerate(row["regions"]):
        view.inspection(poses, row, region=i, only=i == 1)
        assert view._only == (i == 1)
        path = "/World/Inspection/Intersection"
        m = UsdGeom.Mesh.Get(view.stage, path)
        xf = np.asarray(m.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        actual = np.asarray(m.GetPointsAttr().Get()) + xf[3, :3]
        np.testing.assert_allclose(actual, v, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(m.GetFaceVertexIndicesAttr().Get()), t.ravel())
        subsets = UsdShade.MaterialBindingAPI(m.GetPrim()).GetMaterialBindSubsets()
        groups = {}
        for sub in subsets:
            material, _ = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()
            groups[material.GetPrim().GetName()] = np.asarray(sub.GetIndicesAttr().Get())
        active = groups["intersection"]
        np.testing.assert_array_equal(np.sort(np.r_[active, groups["other_region"]]), np.arange(len(t)))
        part = region["mesh"]
        np.testing.assert_array_equal(v[t[active]], np.asarray(part["vertices_m"])[part["triangles"]])
        assert visible(view, "Inspection/Intersection/Outline")
        assert view.background_mode == "ghost"
    view.clear_inspection()
    assert not view.stage.GetPrimAtPath("/World/Inspection")


@pytest.mark.parametrize("nu", (36, 100))
def test_dense_or_smooth_region_uses_bounded_corner_marks(scene, nu):
    from pxr import UsdGeom
    view, _ = scene
    vertices, faces = shapes.sphere(nu=nu, nv=nu // 2)
    mesh = dict(vertices_m=vertices.tolist(), triangles=faces.tolist())
    view._intersection(mesh, [dict(region_id=0, mesh=mesh)], 0)
    marks = UsdGeom.Mesh.Get(view.stage, "/World/Inspection/Intersection/Corners")
    assert marks and len(marks.GetPointsAttr().Get()) < 512
    assert not view.stage.GetPrimAtPath("/World/Inspection/Intersection/Outline")
    np.testing.assert_allclose(np.asarray(
        UsdGeom.Mesh.Get(view.stage, "/World/Inspection/Intersection").GetPointsAttr().Get()
    ), vertices, rtol=0, atol=1e-7)


def test_hide_restores_whole_pair_with_inputs_unchanged(scene):
    from pxr import UsdGeom
    from inspection import Inspector, selected
    view, demo = scene
    inspector = Inspector(demo)
    poses, row = selected(inspector.snapshot, inspector.measure_pair(0, 1))
    for show in (True, False, True):
        view.inspection(poses, row, show=show)
        assert bool(view.stage.GetPrimAtPath("/World/Inspection/Intersection")) == show
        for i, side in enumerate(("a", "b")):
            rendered = UsdGeom.Mesh.Get(view.stage, f"/World/pair/o{i}")
            model = demo.scenario.model
            if show:
                vertices = row["pair_surfaces"][side]["vertices_m"]
            else:
                vertices, _ = model.geometry[model.mesh_names[model.mesh[i]]]
            np.testing.assert_allclose(np.asarray(rendered.GetPointsAttr().Get()), vertices, atol=1e-6)
            np.testing.assert_array_equal(np.asarray(view._ops["pair", i].Get()).T, poses[i])
            np.testing.assert_array_equal(poses[i], demo.pose(i))
        assert demo.revision == 0
