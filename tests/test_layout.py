"""Proposals compare placements only. They cannot modify the committed layout."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import fabclash as fc
from fabclash.layout import LayoutTrial, _difference
from fabclash.shapes import box, xform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import proposals  # noqa: E402


def boxes(*xs):
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*box()))
    s.set_rule(0, 0, 0.1)
    for x in xs:
        s.add_instance(m, xform((x, 0, 0)))
    return s


def test_incremental_deltas_include_moving_pairs_and_keep_unrelated_violations():
    scene = boxes(-2, 3, 5, 5.5)  # no precomputed list
    trial = LayoutTrial(fc.measurement_snapshot(scene))
    for distance, category, kind in ((.9, "added", "hard"), (.5, "persistent", "hard"),
                                     (1.05, "changed", "clearance"), (2.6, "resolved", None)):
        frame = trial.update({0: xform(), 1: xform((distance, 0, 0))})
        target, raw = trial.settle(frame["target_id"])
        assert frame["before_count"] == 1
        assert frame["after_count"] == len(raw) == (1 if kind is None else 2)
        assert not frame["path_checked"]
        assert any((r["a"], r["b"]) == (2, 3) for r in frame["delta"]["persistent"])
        assert any((r["a"], r["b"], r["after"]) == (0, 1, kind) for r in frame["delta"][category])
        assert [r["status"] for r in frame["affected"]] == ([] if kind is None else [kind])
        assert not any(r["present_at_start"] for r in frame["affected"])
        assert target._scene.transform(1)[0, 3] == distance
    assert scene.transform(0)[0, 3] == -2 and scene.transform(1)[0, 3] == 3


def test_assembly_follows_absolute_root_rotation():
    scene = fc.Scene()
    mesh = scene.add_mesh(fc.Mesh(*box()))
    scene.add_instance(mesh, xform(), group=4)
    scene.add_instance(mesh, xform((2, 0, 0)), group=4)
    scene.add_instance(mesh, xform((0, 2, 0)))
    trial = LayoutTrial(fc.measurement_snapshot(scene))
    with pytest.raises(ValueError, match="roots"):
        trial.update({1: xform()})
    frame = trial.update({0: xform(rpy=(0, 0, np.pi/2))})
    assert frame["moved_ids"] == [0, 1]
    snap, rows = trial.settle(frame["target_id"])
    assert [(r["a"], r["b"]) for r in rows] == [(1, 2)]
    trial.update({0: xform()})
    np.testing.assert_allclose(snap._scene.transform(1)[:3, 3], [0, 2, 0], atol=1e-12)
    np.testing.assert_array_equal(scene.transform(1), xform((2, 0, 0)))


def test_new_target_rule_or_editor_invalidates_previous_result():
    s = boxes(0, 2)
    editor = fc.Editor(s)
    trial = LayoutTrial(fc.measurement_snapshot(editor), editor=editor)
    old = trial.update({1: xform()})["target_id"]
    goal = xform((.7, 0, 0))
    latest = trial.update({1: goal})["target_id"]
    goal[:] = 0.  # inputs must not alias a deferred full check
    assert not trial.is_current(old)
    assert not trial.is_current(latest, fc.Editor(s))
    with pytest.raises(RuntimeError, match="stale"):
        trial.settle(old)
    assert trial.settle(latest)[0]._scene.transform(1)[0, 3] == .7
    editor.set_rule(0, 0, 0, .5)
    assert not trial.is_current(latest)
    with pytest.raises(RuntimeError, match="stale"):
        trial.settle(latest)
    with pytest.raises(RuntimeError, match="stale"):
        trial.update({1: xform()})


def test_invalid_targets_and_unresolved_evidence():
    trial = LayoutTrial(fc.measurement_snapshot(boxes(0, 2)))
    for goals in ({}, {2: xform()}, {1: np.zeros((4, 4))}):
        with pytest.raises(ValueError):
            trial.update(goals)
    assert trial.update({1: xform()})["after_count"] == 1
    with pytest.raises(ValueError, match="selection"):
        trial.update({0: xform()})
    delta = _difference({(1, 2): "unknown"}, {(2, 3): "unknown"})
    assert not delta["added"] and not delta["resolved"] and len(delta["pending"]) == 2


def test_direct_measurements_cannot_lose_target_identity():
    trial = LayoutTrial(fc.measurement_snapshot(boxes(0, 2)))
    name = trial.update({1: xform((4, 0, 0))})["target_id"]
    for kind, t, gap in (("target", None, 3.), ("path_sample", .25, 1.5)):
        snapshot, _ = trial.settle(name, pose_kind=kind, t=t)
        row = fc.measure_clearance(snapshot, 0, 1)
        assert (row["pose_kind"], row["target_id"], row["t"]) == (kind, name, t)
        assert row["surface_gap_m"] == pytest.approx(gap)
        with pytest.raises(ValueError, match="committed"):
            LayoutTrial(snapshot)
    with pytest.raises(ValueError, match="path sample"):
        trial.settle(name, pose_kind="path_sample", t=1.)
    with pytest.raises(ValueError, match="invalid"):
        trial.settle(name, pose_kind="committed")


def test_named_support_cannot_be_bypassed_by_static_move():
    s = fc.Scene()
    mesh = s.add_mesh(fc.Mesh(*box()))
    s.add_instance(mesh, xform())
    s.add_instance(mesh, xform((0, 0, 1)))
    editor = fc.Editor(s, supports=[(1, 0)])
    trial = LayoutTrial(fc.measurement_snapshot(editor), editor=editor)
    with pytest.raises(ValueError, match="support"):
        trial.update({1: xform((0, 0, .999999))})
    assert editor.revision == 0


def _limited_editor(x, visits=1):
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*box(subdiv=4)))
    s.set_rule(0, 0, .5)
    for pos in (0, x):
        s.add_instance(m, xform((pos, 0, 0)))
    return fc.Editor(s, fc.Options(max_visits=visits))


def test_unknown_endpoint_has_no_fake_origin_and_is_strict_json():
    ed = _limited_editor(3.)
    trial = LayoutTrial(fc.measurement_snapshot(ed), editor=ed)
    frame = trial.update({1: xform((1.25, 0, 0))})
    target, rows = trial.settle(frame["target_id"])
    report = fc.scan_plant(target)
    assert frame["delta"]["pending"] and not report["complete"]
    for row in (frame["affected"][0], rows[0], report["rows"][0]):
        assert row["status"] == "unknown" and row["point_kind"] == "unavailable"
        assert row["point_a"] is row["point_b"] is row["distance"] is None
    json.dumps([frame, rows, report], allow_nan=False)


def test_partial_face_evidence_is_provisional_and_true_contact_stays_zero():
    ed = _limited_editor(3., visits=15)
    trial = LayoutTrial(fc.measurement_snapshot(ed))
    row, = trial.update({1: xform((.93, .2, .1))})["affected"]
    assert row["status"] == "unknown" and not row["exact"]
    assert row["point_kind"] == "provisional" and row["distance"] > 0
    assert row["ta"] is not None and row["tb"] is not None
    contact, = trial.update({1: xform((1., 0, 0))})["affected"]
    assert contact["status"] == "contact" and contact["distance"] == 0
    assert contact["point_a"] is not None and contact["point_a"] == contact["point_b"]


@pytest.mark.parametrize("start, destination, branch", [(1.2, 4., "initial"), (3., -3., "hits")])
def test_unknown_path_is_not_a_measured_hit_or_approval(start, destination, branch):
    ed = _limited_editor(start)
    goals = {1: xform((destination, 0, 0))}
    path = proposals._path(fc.measurement_snapshot(ed), ed, goals, "target")
    assert path["status"] == ed.commit(0, goals)["status"] == "REVIEW"
    assert ed.revision == 0 and ed.transform(1)[0, 3] == start
    row, = path[branch]
    assert row["status"] == "unknown" and row["point_kind"] == "unavailable"
    if branch == "initial":
        assert path["t_safe"] is None and not path["certified"]
        assert row["point_a"] is row["point_b"] is row["distance"] is None
    else:
        assert row["pa_m"] is row["pb_m"] is row["distance_m"] is None
        assert 0 <= row["t_clear"] <= row["t"] < 1
    json.dumps(path, allow_nan=False)


def test_drag_report_keeps_path_target_and_sample_separate():
    data = proposals.drag_report()
    json.dumps(data, allow_nan=False)
    assert data["original_unchanged"] and data["moved_count"] == 16 and data["complete"]
    frames = data["frames"]
    assert [f["offset_mm"] for f in frames] == [180, 190, 210, 215, 1000, 215, 180]
    assert len({f["target_id"] for f in frames}) == 7
    assert frames[0]["delta_from_target_id"] is None
    assert all(cur["delta_from_target_id"] == prev["target_id"]
               and cur["previous_count"] == prev["after_count"] for prev, cur in zip(frames, frames[1:]))
    assert [len(f["rows"]) for f in frames] == [0, 14, 14, 14, 0, 14, 0]
    for f in frames:
        assert f["full_match"] and f["path_checked"] and f["path"]["certified"]
        for row in f["rows"]:
            assert row["target_id"] == f["target_id"] and row["pose_kind"] == "target"
            if f["offset_mm"] == 190:
                assert row["shortfall_m"] == pytest.approx(.005, abs=1e-10)
            elif f["offset_mm"] == 210:
                assert row["overlap_m3"] == 0
            else:
                assert row["overlap_m3"] == pytest.approx(96.337e-6, abs=1e-9)
    far = frames[4]
    path, sample = far["path"], data["path_sample"]
    assert path["status"] == "BLOCKED" and path["t_safe"] == pytest.approx(.184995, abs=2e-6)
    assert path["hits"] and not any(h["violating"] for h in path["hits"])
    assert sample["target_id"] == far["target_id"] and sample["t"] == .215
    assert len(sample["rows"]) == 14
    assert all(r["pose_kind"] == "path_sample" and r["t"] == .215 and r["overlap_m3"] > 0
               for r in sample["rows"])


def test_layout_report_uses_the_same_start_and_never_authorizes_transport():
    data = proposals.layout_report()
    json.dumps(data, allow_nan=False)
    assert data["original_unchanged"] and data["complete"] and not data["path_checked"]
    assert len(data["original_rows"]) == data["original_count"] == 12
    restore, cart300, cart500, cart1500 = data["proposals"]
    assert [p["after_count"] for p in data["proposals"]] == [11, 12, 11, 10]
    for p in data["proposals"]:
        assert p["before_count"] == 12 and p["full_match"] and not p["path_checked"]
        assert p["delta_from_target_id"] is None
        assert len(p["rows"]) == p["after_count"]
        assert all(r["pose_kind"] == "alternative" and r["target_id"] == p["target_id"] for r in p["rows"])
        assert not p["delta"]["added"]
    assert restore["delta"]["resolved"] == [dict(a=11496, b=13692, before="hard", after=None)]
    assert cart300["delta"]["changed"] == [dict(a=13626, b=13833, before="hard", after="contact")]
    assert cart500["delta"]["resolved"] == [dict(a=13626, b=13833, before="hard", after=None)]
    assert {r["a"] for r in cart1500["delta"]["resolved"]} == {13626, 13627}
    batch = data["batch"]
    assert batch["moved_ids"] == [13692, 13833] and batch["full_match"]
    assert batch["before_count"] == 12 and batch["after_count"] == len(batch["rows"]) == 9
    assert batch["targets"] == restore["targets"] + cart1500["targets"]
    assert batch["delta"]["resolved"] == restore["delta"]["resolved"] + cart1500["delta"]["resolved"]
