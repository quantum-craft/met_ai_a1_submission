"""Analytical controls for region location, volume, failure paths and policy separation."""
import json
import math

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes as sh, solids
from fabclash.detail import detail_rows


def pair(a=None, b=None, *, x=0., transform=None, group=0, allow=False, options=None, **capture):
    s = fc.Scene()
    world = np.eye(4) if transform is None else transform
    s.set_rule(0, 1, 0., fc.Policy.ALLOW_CONTACT if allow else fc.Policy.CHECK)
    for i, asset in enumerate((a, b)):
        mesh = fc.Mesh(*(asset if asset is not None else sh.box()))
        s.add_instance(s.add_mesh(mesh), world @ sh.xform((i*x, 0., 0.)), i, group=group)
    return fc.measurement_snapshot(s, options=options, **capture)


@pytest.mark.parametrize("x", [1.25, 1., .9998, .99, .75, 0.])
def test_unit_boxes_intersection_and_optional_render_mesh(x):
    sn = pair(x=x)
    row = fc.measure_interference(sn, 0, 1, include_mesh=True)
    assert row["complete"] and row["overlap_m3"] == pytest.approx(max(0., 1-x), abs=1e-12)
    assert row["verdict"] == ("CLEAR" if x > 1 else "BLOCKED")
    if x < 1:
        assert row["point_kind"] == "interior"
        assert row["region_size_m"] == pytest.approx([1-x, 1., 1.])
        assert 0 < row["inscribed_diameter_lb_m"] <= 1-x + 1e-12
        mesh = row["intersection_mesh"]
        v, t = np.asarray(mesh["vertices_m"]), np.asarray(mesh["triangles"])
        assert sh.signed_volume(v, t) == pytest.approx(1-x, abs=1e-12)
        assert len(row["regions"]) == 1 and row["shortfall_m"] is None
    else:
        assert not row["regions"] and "intersection_mesh" not in row
    json.dumps(row, allow_nan=False)


def test_swap_rigid_transform_far_origin_and_world_vertices():
    world = sh.xform((1e6, -2e6, 3e6), (.3, -.4, .8))
    sn = pair(x=.75, transform=world)
    for a, b in [(0, 1), (1, 0)]:
        row = fc.measure_interference(sn, a, b, include_mesh=True, abs_tol_m=1e-7)
        assert row["overlap_m3"] == pytest.approx(.25, rel=1e-9, abs=1e-12)
        assert row["complete"] and row["geometry"] == "overlap"
        v = np.asarray(row["intersection_mesh"]["vertices_m"])
        np.testing.assert_allclose([v.min(0), v.max(0)], row["region_box_m"], atol=1e-9, rtol=0)
        p = (np.asarray(row["point_m"]) - world[:3, 3]) @ world[:3, :3]
        for centre in (0., .75):
            assert max(abs(p - [centre, 0., 0.])) < .5


def test_positive_parts_union_not_sum_and_separate_regions():
    surrounding = sh.box((6, 6, 6))
    pieces = sh.merge([sh.box(), sh.box(center=(.75, 0, 0)), sh.box(center=(-2, 0, 0))])
    sn = pair(surrounding, pieces, assembly_meshes=[1])
    for a, b in [(0, 1), (1, 0)]:
        r = fc.measure_interference(sn, a, b)
        assert r["complete"] and r["overlap_m3"] == pytest.approx(2.75)
        assert [p["overlap_m3"] for p in r["regions"]] == pytest.approx([1.75, 1.])
        assert r["contains"] == ("b_contains_a" if a else "a_contains_b")
        assert r["component_ids"]["a_in_b" if a else "b_in_a"] == [0, 1]
        assert r["shortfall_m"] is None and r["surface_gap_m"] > 0


def test_partial_and_mutual_containment_do_not_charge_whole_component_set():
    a = sh.merge([sh.box((3, 3, 3)), sh.box(center=(6, 0, 0))])
    b = sh.merge([sh.box(), sh.box((3, 3, 3), center=(6, 0, 0)), sh.box(center=(15, 0, 0))])
    r = fc.measure_interference(pair(a, b, assembly_meshes=[0, 1]), 0, 1)
    assert r["complete"] and r["contains"] == "mutual_components"
    assert [len(x) for x in r["component_ids"].values()] == [1, 1]
    assert r["overlap_m3"] == pytest.approx(2.)
    assert r["surface_gap_m"] == pytest.approx(1.)


def test_hole_and_concave_region_require_verified_interior():
    plate = sh.plate_with_holes(-2, 2, -2, 2, -.5, .5, [(-.75, .75, -.75, .75)])
    hole = fc.measure_interference(pair(plate), 0, 1)
    assert hole["complete"] and hole["surface_gap_m"] == pytest.approx(.25)
    assert not hole["regions"] and hole["overlap_m3"] == 0.
    annulus = fc.measure_interference(pair(plate, sh.box((3, 3, 2))), 0, 1)
    assert annulus["overlap_m3"] == pytest.approx(9 - 1.5**2)
    assert .75 < max(abs(v) for v in annulus["point_m"][:2]) < 1.5
    assert annulus["inscribed_diameter_lb_m"] > 0.


def test_contact_exemption_and_same_group_cannot_hide_shallow_overlap():
    for group in (0, 3):
        sn = pair(x=.9998, allow=True, group=group)
        assert not fc.scan_plant(sn)["rows"]
        report = fc.audit_volumes(sn)
        r, = report["rows"]
        assert report["complete"] and not r["policy_listed"]
        assert r["policy_verdict"] == ("NOT_APPLICABLE" if group else "CLEAR")
        assert r["overlap_m3"] == pytest.approx(.0002, abs=1e-12)
    raw = fc.plant_details(pair(x=.9998))["rows"][0]
    assert raw["status"] == "contact" and raw["geometry"] == "overlap"


def test_crossing_micro_rods_measure_positive_volume_without_a_reliable_surface_pair():
    o = fc.Options()
    o.eps_depth = 10e-6
    sn = pair(sh.box((1e-3, 24e-6, 24e-6)), sh.box((24e-6, 1e-3, 24e-6), (150e-6, 200e-6, 0)),
              options=o, allow=True)
    assert not fc.scan_plant(sn)["rows"]
    audit = fc.audit_volumes(sn)
    r, = audit["rows"]
    assert audit["complete"] and r["geometry"] == "overlap"
    assert math.isclose(r["overlap_m3"], (24e-6)**3, rel_tol=1e-9, abs_tol=1e-24)
    assert r["point_kind"] == "interior"
    assert r["point_m"] == pytest.approx([150e-6, 0, 0], abs=1e-14)


def test_ulp_sliver_cannot_get_a_clean_audit():
    sn = pair(x=np.nextafter(1., 0.), allow=True)
    audit = fc.audit_volumes(sn)
    assert audit["pending_count"] == 1 and not audit["complete"]
    r, = audit["rows"]
    assert r["verdict"] == "REVIEW" and r["overlap_m3"] is None
    if r.get("volume_upper_m3"):
        assert r["volume_upper_m3"] >= 1 - np.nextafter(1., 0.)


def test_missing_dependency_no_fake_zero_or_failed_gap(monkeypatch):
    def missing():
        raise solids.Unresolved("manifold3d_unavailable")
    monkeypatch.setattr(solids, "_backend", missing)
    sn = pair(x=.2)
    for report in (fc.plant_details(sn), fc.audit_volumes(sn)):
        assert not report["complete"] and report["pending_count"] == 1
        r, = report["rows"]
        assert r["verdict"] == "REVIEW" and r["reason"] == "manifold3d_unavailable"
        assert r["overlap_m3"] is None
    assert fc.measure_interference(pair(x=2.), 0, 1)["surface_gap_m"] == pytest.approx(1.)


def test_classifier_boolean_conflict_and_failed_witness(monkeypatch):
    sn = pair(x=.7)
    with monkeypatch.context() as m:
        m.setattr(solids, "intersection", lambda *args, **kw: dict(overlap_m3=0., regions=[]))
        row, = fc.plant_details(sn)["rows"]
        assert not row["complete"] and row["reason"] == "empty_boolean_conflicts_with_penetration"
        assert row["overlap_m3"] is None
    def fail(*args):
        raise solids.Unresolved("no_verified_interior")
    monkeypatch.setattr(solids, "_inside", fail)
    r = fc.measure_interference(sn, 0, 1)
    assert r["verdict"] == "REVIEW" and r["point_m"] is None and r["overlap_m3"] is None


def test_unsupported_shell_budget_sheet_and_mismatched_pose():
    v, t = sh.box()
    for bad in (t[:-1], t[:, ::-1], np.vstack([t, [0, 0, 0]])):
        sn = pair((v, bad), strict=False)
        r = fc.measure_interference(sn, 0, 1)
        assert not r["complete"] and r["overlap_m3"] is None
        audit = fc.audit_volumes(sn)
        assert audit["asset_issues"] and not audit["complete"]
    sheet = pair((v, t[:-1]), surface_ids=[0])
    assert fc.measure_interference(sheet, 0, 1)["overlap_m3"] is None
    assert fc.audit_volumes(sheet)["surface_pairs_skipped"] == 1
    sn = pair()
    audit = fc.audit_volumes(sn, max_pairs=0)
    assert not audit["complete"] and audit["pending_count"] == audit["omitted_count"] == 1
    with pytest.raises(ValueError, match="target"):
        detail_rows(sn, [], pose_kind="target", target_id="new")


def test_generated_library_uses_pre_weld_topology_verified_against_source():
    m = fab.make_fab(**fab.SIZES["L"])
    s = m.build()
    sn = fc.measurement_snapshot(s, model=m, assembly_meshes=range(s.num_meshes))
    assert len(sn._sources) == 9 and len(sn._assemblies) == 38
    assert len(m.meshes) == 91 and not sn.asset_issues()
    # Long guide rail at a slab cut-out. Reversing the query gives a different
    # source triangle when a witness from the first frame is too inaccurate.
    contact = fc.measure_interference(sn, 1010, 11628)
    assert contact["complete"] and contact["upper_m"] < 1e-9
    assert contact["overlap_m3"] == 0 and contact["geometry"] == "contact"
    for i, key in ((1010, "a"), (11628, "b")):
        xf = s.transform(i)
        pt = (contact["p" + key + "_m"] - xf[:3, 3]) @ xf[:3, :3]
        assert s.mesh(s.mesh_of(i)).point_distance(pt[None])[0] < 1e-10
    for i in range(s.num_meshes):
        assert solids.solid_asset(sn, i).volume() > 0
    assert fc.plant_details(sn)["rows"] == []
    for scope in ("all", "equipment_structure"):
        report = fc.plant_details(sn, scope=scope)
        assert report["complete"] and not report["rows"]
    audit = fc.audit_volumes(sn, scope="equipment_structure")
    assert audit["complete"] and not audit["rows"]
    i = next(iter(sn._sources))
    v, f = m._unwelded[i]
    m._unwelded[i] = (v + 1., f)
    assert fc.measurement_snapshot(s, model=m, assembly_meshes=range(s.num_meshes),
                                   strict=False).asset_issues()
    assert solids.solid_asset(sn, i).volume() > 0
