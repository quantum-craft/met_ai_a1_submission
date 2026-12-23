"""Asset semantics, missing evidence and class-scoped scan regressions."""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes as sh


def nested(*, broken=None, offset=(.3, .2, .1), required=0.):
    scene = fc.Scene()
    for i, size in enumerate((4., .5)):
        v, t = sh.box((size,) * 3)
        m = scene.add_mesh(fc.Mesh(v, t[:-1] if i == broken else t))
        scene.add_instance(m, sh.xform(offset if i else (0, 0, 0)), i)
    scene.set_rule(0, 1, required)
    return scene


def test_containment_is_not_a_passing_gap():
    snap = fc.measurement_snapshot(nested())
    for a, b, direction in [(0, 1, "a_contains_b"), (1, 0, "b_contains_a")]:
        row = fc.measure_clearance(snap, a, b)
        assert row["geometry"] == "contained" and row["contains"] == direction
        assert row["surface_gap_m"] == pytest.approx(1.45)
        assert row["margin_m"] is None and row["overlap_m3"] is None
        assert row["verdict"] == "BLOCKED" and not row["complete"]


@pytest.mark.parametrize("bad", [0, 1])
def test_invalid_solid_partial_preserves_evidence(bad):
    s = nested(broken=bad)
    with pytest.raises(ValueError, match="ambiguous solid"):
        fc.measurement_snapshot(s)
    snap = fc.measurement_snapshot(s, strict=False)
    report = fc.scan_plant(snap)
    assert not report["complete"] and report["pending_pairs"] == [(0, 1)]
    issue, = report["asset_issues"]
    assert issue["ids"] == [bad] and issue["diagnostic"]["open_edges"] > 0
    assert fc.measure_clearance(snap, 0, 1)["verdict"] == "REVIEW"
    if bad == 0:
        assert report["rows"] == []
    else:
        row, = report["rows"]
        assert row["status"] == "contained" and row["quality"] == "provisional"
    json.dumps(report, allow_nan=False)


def test_no_candidate_still_exposes_missing_solid_without_remote_unknown():
    snap = fc.measurement_snapshot(nested(broken=0, offset=(100, 0, 0)), strict=False)
    report = fc.scan_plant(snap)
    assert report["asset_issues"] and not report["complete"]
    assert not report["rows"] and not report["pending_pairs"] and not report["candidates"]
    empty = fc.scan_plant(snap, scope="equipment_structure", equipment_classes=[fab.UTILITY])
    assert not empty["complete"]  # broken structure still in scope, no equipment
    with pytest.raises(ValueError):
        fc.scan_plant(snap, scope="invalid")


def test_invalid_solid_does_not_erase_surface_shortfall_or_contact():
    s = nested(broken=0, offset=(2.26, 0, 0), required=.025)
    report = fc.scan_plant(fc.measurement_snapshot(s, strict=False))
    row, = report["rows"]
    assert not report["complete"] and row["status"] == "clearance"
    assert row["distance"] == pytest.approx(.01)
    contact = nested(broken=0, offset=(2.25, 0, 0), required=.025)
    report = fc.scan_plant(fc.measurement_snapshot(contact, strict=False))
    assert not report["complete"] and report["rows"][0]["status"] == "contact"


def test_explicit_sheet_omits_solid_containment_and_respects_contact_policy():
    snap = fc.measurement_snapshot(nested(broken=1), surface_ids=[1])
    report = fc.scan_plant(snap)
    assert report["complete"] and report["surface_ids"] == [1] and not report["rows"]
    assert report["reported_count"] == 0 and report["native_stats"]["clashes"] == 1
    # Only the distance between the sheets matters.
    assert fc.measure_clearance(snap, 0, 1)["verdict"] == "CLEAR"
    s = nested(offset=(2.2499, 0., 0.))
    s.set_rule(0, 1, 0., fc.Policy.ALLOW_CONTACT)
    snap = fc.measurement_snapshot(s, surface_ids=[1])
    assert fc.measure_clearance(snap, 0, 1)["verdict"] == "CLEAR"
    assert fc.scan_plant(snap)["reported_count"] == 0


def test_invalid_orientation_and_degenerate_solid():
    v, t = sh.box()
    for tris in (t[:, ::-1], np.vstack((t, [0, 0, 0]))):
        s = fc.Scene()
        s.add_instance(s.add_mesh(fc.Mesh(v, tris)), np.eye(4))
        with pytest.raises(ValueError):
            fc.measurement_snapshot(s, assembly_meshes=[0])


def test_known_positive_parts_valid_only_for_disjoint_box_query():
    s = fc.Scene()
    union = sh.merge([sh.box(), sh.box(center=(.75, 0., 0.))])
    s.add_instance(s.add_mesh(fc.Mesh(*union)), sh.xform())
    cube = s.add_mesh(fc.Mesh(*sh.box()))
    s.add_instance(cube, sh.xform((2., 0, 0)))
    s.add_instance(cube, sh.xform((1., 0, 0)))
    with pytest.raises(ValueError):
        fc.measurement_snapshot(s)
    sn = fc.measurement_snapshot(s, assembly_meshes=[0])
    assert fc.measure_clearance(sn, 0, 1)["surface_gap_m"] == pytest.approx(.25)
    assert fc.measure_clearance(sn, 0, 2)["reason"] == "assembly_union_required"
    assert (0, 2) in fc.scan_plant(sn)["pending_pairs"]


def test_radius_includes_equality_and_never_changes_clearance():
    snap = fc.measurement_snapshot(nested(offset=(2.5, 0., 0.), required=.1))
    def report(radius):
        return fc.measure_columns(snap, radius, instruments=[1], columns=[0])
    assert not report(.24999)["rows"]
    r, = report(.25)["rows"]
    assert r["radius_boundary"] and r["required_m"] == .1 and r["verdict"] == "CLEAR"
    assert report(.25001)["complete"]
    for bad in (-.1, np.nan, np.inf):
        with pytest.raises(ValueError):
            report(bad)
    with pytest.raises(ValueError):
        fc.measure_columns(snap, .1)
    with pytest.raises(ValueError):
        fc.measure_columns(snap, .1, instruments=[1], columns=[1])


def test_large_local_coordinates_cancel_at_world_origin():
    x = 1e8
    ulp = np.spacing(x)
    v, t = sh.box()
    v[:, 0] = np.where(v[:, 0] < 0, x + ulp, x + 1 + 2 * ulp)
    s = fc.Scene()
    s.add_instance(s.add_mesh(fc.Mesh(v, t)), sh.xform((-x, 0, 0)), fab.STRUCT)
    s.add_instance(s.add_mesh(fc.Mesh(*sh.box())), sh.xform((-.525, 0, 0)), fab.PRECISION)
    required = .025 + ulp + 2e-9
    s.set_rule(fab.STRUCT, fab.PRECISION, required)
    snap = fc.measurement_snapshot(s)
    assert s.world_box(0)[0][0] <= ulp
    assert fc.measure_clearance(snap, 0, 1)["verdict"] == "REVIEW"
    for scope in ("all", "equipment_structure"):
        scan = fc.scan_plant(snap, scope=scope)
        assert scan["candidates"] == 1 and not scan["complete"]
        assert scan["pending_pairs"] == [(0, 1)]
    near = fc.measure_columns(snap, required, instruments=[1], columns=[0])
    assert not near["complete"] and near["candidates"] == 1
    assert near["rows"][0]["verdict"] == "REVIEW"


def test_l_plant_radius_matches_exhaustive_and_scope_matches_full(monkeypatch):
    model = fab.make_fab(**fab.SIZES["L"])
    # The generator constructs these four instrument meshes from positive solids.
    parts = {model.mesh[i] for i, c in enumerate(model.cls) if c == fab.PRECISION}
    scene = model.build()
    sn = fc.measurement_snapshot(scene, model=model, assembly_meshes=parts, strict=False)
    near = fc.measure_columns(sn, 3.)
    assert near["complete"] and near["candidates"] == 362
    assert near["possible_pairs"] == 158004 and near["cross_floor"] == 134
    got = {(r["a"], r["b"]): r["surface_gap_m"] for r in near["rows"]}
    cols = [i for i, name in enumerate(model.tag) if name == "column"]
    expected = {}
    for i, cls in enumerate(model.cls):
        if cls == fab.PRECISION:
            for j in cols:
                q = scene.measure_pair(i, j)
                if q["witness_m"] <= 3.:
                    expected[i, j] = q["witness_m"]
    assert len(got) == 334 and got == expected
    for inject in (False, True):
        if inject:
            fab.inject_violations(model)
            sn = fc.measurement_snapshot(model.build(), model=model, strict=False)
        full = fc.scan_plant(sn)
        assert (full["candidates"], len(full["rows"])) == ((23815, 12) if inject else (23794, 0))
        def no_full(*_):
            pytest.fail("scoped mode must not scan all pairs")
        with monkeypatch.context() as m:
            m.setattr(fc.Scene, "check_all", no_full)
            m.setattr(fc.Scene, "candidates", no_full)
            roles = fc.scan_plant(sn, scope="equipment_structure")
        n = 2779 if inject else 2778
        assert roles["possible_pairs"] == n * 11680
        assert sum(roles["class_counts"].values()) == roles["objects"] == n + 11680
        assert roles["candidates"] == (2538 if inject else 2536)
        assert not roles["complete"] and roles["asset_issues"]
        assert [(r["a"], r["b"], r["status"]) for r in roles["rows"]] == (
            [(11496, 13692, "hard")] if inject else [])
        if inject:
            r, = roles["rows"]
            assert r["name_a"] == "stair" and r["name_b"] == "tool_small_2"
            assert r["floor_a"] == r["floor_b"] == 1
            assert r["ta"] is not None and r["tb"] is not None
            assert math.dist(r["point_a"], r["point_b"]) < 1e-9
        json.dumps(roles, allow_nan=False)


@pytest.mark.parametrize("name", ["precision", "structure", "columns"])
def test_standalone_json_report(name):
    path = Path(__file__).resolve().parents[1] / "examples/interview/console.py"
    report = json.loads(subprocess.check_output([sys.executable, "-B", str(path), name, "--json"]))
    if name == "precision":
        assert report["complete"]
        assert [r["margin_m"] * 1e6 for r in report["rows"]] == pytest.approx([-1, 0, 1])
    elif name == "structure":
        assert report["complete"] and report["reported_count"] == 1
        assert report["coverage"] == "reported_policy_pairs"
        assert len(report["rows"][0]["regions"]) == 3
        assert report["rows"][0]["overlap_m3"] == pytest.approx(.880658584)
        assert report["rows"][0]["a"] == 11496 and report["rows"][0]["b"] == 13692
    else:
        assert report["complete"] and len(report["rows"]) == 334 and report["cross_floor"] == 134
