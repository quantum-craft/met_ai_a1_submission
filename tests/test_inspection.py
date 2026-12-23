"""The Inspect and Measure data paths without a renderer or a Kit installation."""
from pathlib import Path
import sys

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes, solids
from fabclash.detail import detail_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import controller as ctl  # noqa: E402
import inspection  # noqa: E402
import presentation as present  # noqa: E402
from console import precision_report  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return ctl.Demo(keep_geometry=True)


def test_inspect_source_and_world_mesh_no_duplicate_storage(demo):
    sc = demo.open("injected")
    inspector = inspection.Inspector(demo)
    snap = inspector.snapshot
    report = inspector.scan()
    structure = inspector.scan("equipment_structure")
    assert report["complete"] and report["reported_count"] == 12
    assert sum(r["quantity"] == "reserved_space" for r in report["rows"]) == 3
    structural = [r for r in report["rows"] if fab.STRUCT in (r["class_a"], r["class_b"])]
    assert len(structural) == 4
    assert sum(fab.PIPE in (r["class_a"], r["class_b"]) for r in structural) == 3
    assert structure["complete"] and structure["candidates"] == 2538
    assert structure["reported_count"] == 1
    stair = structure["rows"][0]
    assert (stair["a"], stair["b"]) == inspection.STAIR_PAIR
    assert len(stair["regions"]) == 3
    assert stair["overlap_m3"] == pytest.approx(.880658584, abs=1e-9)
    assert all("intersection_mesh" not in r for r in report["rows"])
    meshes = 0
    for row in report["rows"]:
        poses, rich = inspection.selected(snap, row)
        assert list(poses) == [row["a"], row["b"]]
        assert rich["status"] == row["status"]
        assert rich["complete"] and "intersection_mesh" not in row
        assert all(np.array_equal(xf, sc.editor.transform(i)) for i, xf in poses.items())
        if not row["overlap_m3"]:
            assert "intersection_mesh" not in rich
            assert rich["shortfall_m"] == pytest.approx(row["shortfall_m"])
            if row["a"] == 13625:
                assert rich["quality"] == "bounded_volume" and rich["overlap_m3"] is None
            continue
        meshes += 1
        data = rich["intersection_mesh"]
        v, t = np.array(data["vertices_m"]), np.array(data["triangles"])
        np.testing.assert_allclose([v.min(0), v.max(0)], rich["region_box_m"], rtol=0, atol=1e-9)
        assert shapes.signed_volume(v, t) == pytest.approx(row["overlap_m3"], rel=1e-9, abs=1e-12)
        if row["a"] == 220:
            assert rich["point_m"] == pytest.approx([18., 4.5, 5.625])
        if row["a"] == 15231:
            assert rich["quantity"] == "reserved_space" and rich["geometry"] == "contained"
            assert rich["overlap_m3"] == pytest.approx(.32)
    assert meshes == 8 and inspector.snapshot is snap
    assert demo.revision == 0


def test_category_order_preserves_source_and_keeps_bound_in_both_lists(demo):
    demo.open("injected")
    rows = inspection.Inspector(demo).scan()["rows"]
    keys = [present.row_key(r) for r in rows]
    views = {name: present.visible_rows(rows, name) for name in present.FILTERS}
    assert views["All"] == list(range(12))
    assert len(views["Short"]) == 4
    assert len(views["Material"]) + len(views["Zone"]) == 8
    assert all(rows[i]["quantity"] == "reserved_space" for i in views["Zone"])
    assert [rows[i]["a"] for i in views["Review"]] == [13625]
    assert set(views["Review"]) <= set(views["Short"])
    for category in ("Material", "Zone", "Short"):
        name = "shortfall_m" if category == "Short" else "overlap_m3"
        values = [rows[i][name] for i in views[category]]
        assert values == sorted(values, reverse=True)
    assert keys == [present.row_key(r) for r in rows]
    for r in rows:
        assert present.identity(r) in present.row_text(r)
        assert present.identity(r) in present.detail_text(r)
        eye, aim = present.camera_for(r)
        assert np.isfinite([eye, aim]).all() and np.linalg.norm(eye - aim) > 0


def test_detail_gap_and_unresolved_do_not_invent_zero_volume():
    _, sn, r = inspection.column(24999)
    text = present.detail_text(r)
    assert "24.999 mm" in text and "Short 0.001 mm" in text and "Margin -1.000 um" in text
    raw = dict(r, complete=False, reason="not verified", overlap_m3=None)
    assert raw["pa_m"] is not None and raw["pb_m"] is not None
    _, unresolved = inspection.selected(sn, raw)
    text = present.detail_text(unresolved)
    assert "not verified" in text and "Gap" not in text and "XYZ" not in text
    assert present.camera_for(unresolved) is None and present.metric(unresolved) == "Review"
    assert present.metric({}) == "Pending"
    assert present.volume(None) == "unresolved" and present.volume(1e-14) != "0.000 cm3"
    assert present.visible_rows([dict(status="contact"), r], "Touch") == [0]


def test_compare_detached_design_pose_and_return_to_source(demo):
    sc = demo.open("injected")
    original = demo.pose(13692).copy()
    inspector = inspection.Inspector(demo)
    change = inspector.compare()
    assert change["before_count"] == 12 and change["after_count"] == 11
    assert (change["before_structure"], change["after_structure"]) == (1, 0)
    assert change["structure_report"]["rows"] == [] and change["structure_report"]["complete"]
    assert not change["path_checked"]
    assert change["delta"]["resolved"] == [dict(a=11496, b=13692, before="hard", after=None)]
    assert list(change["poses"]) == [13692]
    assert not np.array_equal(change["poses"][13692], original)
    assert np.array_equal(change["poses"][13692], demo._base.xf[13692])
    row = change["report"]["rows"][0]
    poses, rich = inspection.selected(change["snapshot"], row)
    assert rich["pose_kind"] == "alternative" and rich["target_id"] == change["target_id"]
    assert list(poses) == [row["a"], row["b"]]
    with pytest.raises(ValueError, match="snapshot"):
        inspection.selected(inspector.snapshot, row)
    assert sc.editor.revision == 0 and np.array_equal(demo.pose(13692), original)
    again = inspector.scan("equipment_structure")
    assert len(again["rows"][0]["regions"]) == 3
    demo.open("injected")
    assert demo.revision == 0
    with pytest.raises(RuntimeError, match="stale"):
        inspector.scan()


def test_target_details_never_draw_the_committed_or_superseded_pose(demo):
    sc = demo.open("move")
    inspector = inspection.Inspector(demo)
    with pytest.raises(ValueError, match="alternative"):
        inspector.compare()
    trial = fc.LayoutTrial(inspector.snapshot, editor=sc.editor)
    target = trial.update(demo.targets(215.))
    snap, clashes = trial.settle(target["target_id"])
    row, = detail_rows(snap, clashes[:1], scope="drag")
    poses, rich = inspection.selected(snap, row)
    assert rich["pose_kind"] == "target" and rich["intersection_mesh"]
    assert rich["overlap_m3"] == pytest.approx(96.337e-6, abs=1e-9)
    moving = next(i for i in poses if i in sc.subject)
    assert np.array_equal(poses[moving], demo.targets(215.)[moving])
    assert not np.array_equal(poses[moving], demo.pose(moving))
    later = trial.update(demo.targets(1000.))
    sample, _ = trial.settle(later["target_id"], pose_kind="path_sample", t=.215)
    with pytest.raises(ValueError, match="snapshot"):
        inspection.selected(sample, row)
    assert demo.commit(50.).status == "ACCEPTED"
    with pytest.raises(RuntimeError, match="stale"):
        inspector.scan()


def test_invalid_or_unavailable_detail_must_not_reuse_a_mesh(demo, monkeypatch):
    demo.open("injected")
    inspector = inspection.Inspector(demo)
    sn = inspector.snapshot
    a, b = inspection.STAIR_PAIR
    direct = fc.measure_interference(sn, a, b)
    _, rich = inspection.selected(sn, direct)
    assert rich["status"] is None and "intersection_mesh" in rich
    for change in (dict(epoch=sn.epoch + 1), dict(name_a="wrong asset"), dict(b=a),
                   dict(overlap_m3=1.), dict(revision=sn.revision + 1), dict(regions=[])):
        with pytest.raises(ValueError):
            inspection.selected(sn, dict(direct, **change))
    with pytest.raises(ValueError):
        inspection.selected(sn, dict(direct, b=-1))
    _, unresolved = inspection.selected(sn, dict(rich, complete=False, verdict="REVIEW"))
    assert "intersection_mesh" not in unresolved and unresolved["point_m"] is None

    def missing():
        raise solids.Unresolved("manifold3d_unavailable")

    monkeypatch.setattr(solids, "_backend", missing)
    _, failed = inspection.selected(sn, direct)
    assert failed["verdict"] == "REVIEW" and not failed["complete"]
    assert failed["reason"] == "manifold3d_unavailable"
    assert "intersection_mesh" not in failed and failed["point_m"] is None


def test_column_matches_cli_including_passing_pairs_and_repeated_poses(demo):
    demo.open("review")
    rev, epoch = demo.revision, demo.epoch
    for ref in precision_report()["rows"]:
        um = ref["input_um"]
        sc, sn, row = inspection.column(um)
        assert len(sc.model) == 2 and sc.subject == [] and len(sc.model.geometry) == 2
        assert sc.model.cls == [fab.STRUCT, fab.PRECISION]
        assert row["status"] == ("clearance" if um < 25000 else "clear")
        for key in ("verdict", "required_m", "margin_m", "surface_gap_m", "pa_m", "pb_m",
                    "lower_m", "upper_m", "policy", "design_m", "shortfall_m"):
            assert row[key] == ref[key]
        _, fresh = inspection.selected(sn, row)
        assert fresh["input_um"] == um and "intersection_mesh" not in fresh
        _, another, _ = inspection.column(um)
        with pytest.raises(ValueError, match="snapshot"):
            inspection.selected(another, row)
    assert (demo.revision, demo.epoch) == (rev, epoch)
    assert inspection.column(0)[2]["status"] == "contact"
    for value in (-1, True, np.bool_(True), 24999.1):
        with pytest.raises((ValueError, TypeError)):
            inspection.column(value)
