"""Headless checks for the common rail and slider path."""
from pathlib import Path
import sys

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import controller as ctl  # noqa: E402
from motion import Motion  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return ctl.Demo()


def capture(demo):
    sc = demo.scenario
    return fc.measurement_snapshot(sc.editor, scene_id=sc.name, model=sc.model,
                                   assembly_meshes=range(len(sc.model.meshes)))


def start(demo, name="move"):
    demo.open(name)
    return Motion(demo, capture(demo))


def test_stair_selection_revokes_prior_commands_and_layout_releases_one_pair(demo, monkeypatch):
    from inspection import Inspector

    sc = demo.open("injected")
    previous = demo.commit_layout_xyz((4000, 0, 0))
    assert previous.reason == "no subject"
    demo.select_stair_machine()
    assert not demo.is_current(previous)
    assert demo.commit_layout_xyz(previous.xyz_mm, previous.revision, epoch=previous.epoch).status == "STALE"
    original = Inspector(demo)
    before = {(r["a"], r["b"]) for r in demo.check_plant().rows}
    assert len(before) == 12 and demo.members() == (13692,)
    assert demo.commit(4000).reason == "start violation"
    assert demo.revision == 0
    edit = Motion(demo, original.snapshot, layout=True)

    def no_sweep(*args, **kwargs):
        pytest.fail("Layout must not run the Move transaction")

    monkeypatch.setattr(sc.editor, "preview", no_sweep)
    monkeypatch.setattr(sc.editor, "commit", no_sweep)
    reply, blocked = edit.preview(1000)
    assert reply.status == "BLOCKED" and not blocked["path_checked"]
    blocked["affected"].clear()
    blocked["end_status"] = "CLEAR"
    assert edit.settle()[1] and not edit.can_commit(1000)
    assert demo.commit_layout_xyz((1000, 0, 0)).status == "BLOCKED"
    assert demo.revision == 0
    reply, clear = edit.preview(4000)
    assert clear["path_status"] == "NOT_CHECKED" and not clear["path_checked"]
    assert reply.proven_mm is reply.stop_xyz_mm is None
    assert not edit.can_commit(4000)
    assert not edit.settle()[1]
    assert not edit.can_commit(4000, blocked["target_id"])
    assert not edit.can_commit(4000.001)
    committed = edit.commit(4000, clear["target_id"])
    assert committed.status == "ACCEPTED" and committed.violations == 11
    assert committed.proven_mm is committed.stop_xyz_mm is None
    assert not edit.can_commit(4000)
    assert demo.revision == 1
    np.testing.assert_allclose(demo.committed_xyz_mm(), (4000, 0, 0), rtol=0, atol=1e-10)
    assert {(r["a"], r["b"]) for r in demo.check_plant().rows} == before - {(11496, 13692)}
    with pytest.raises(RuntimeError, match="stale"):
        original.scan()
    assert not Inspector(demo).scan("equipment_structure")["rows"]


def test_layout_permission_is_not_transferable_to_move(demo):
    move = start(demo)
    layout = Motion(demo, move.snapshot, layout=True)
    for gesture in (move, layout):
        gesture.preview(1000)
        assert not gesture.settle()[1]
    assert not move.can_commit(1000) and layout.can_commit(1000)
    layout.cancel()
    assert not layout.can_commit(1000)
    with pytest.raises(RuntimeError):
        layout.commit(1000)
    layout.preview(1000)
    layout.settle()
    demo.set_rule(fab.STRUCT, fab.PIPE, 40.)
    assert not layout.can_commit(1000) and not move.can_commit(1000)
    with pytest.raises(RuntimeError):
        layout.commit(1000)
    assert demo.committed_offset_mm() == 0


def test_layout_uses_contact_policy_and_never_calls_it_a_clear_path(demo):
    demo.open("review")
    edit = Motion(demo, capture(demo), layout=True)
    for mm, allowed in ((.4, True), (.6, False)):
        reply, frame = edit.preview(mm)
        edit.settle()
        assert not frame["path_checked"] and reply.proven_mm is None
        assert edit.can_commit(mm) == allowed


def test_live_updates_reuse_scratch_and_only_latest_target_can_settle(demo, monkeypatch):
    motion = start(demo)
    with monkeypatch.context() as m:
        def expensive(*args, **kwargs):
            pytest.fail("per-frame update must not fork or perform a full scan")
        m.setattr(fc.Scene, "fork", expensive)
        m.setattr(fc.Scene, "check_all", expensive)
        first, close, far = (motion.preview(mm)[1] for mm in (215., 190., 1000.))
    assert first["path_checked"] and len(first["moved_ids"]) == 16
    assert len(first["affected"]) == len(first["delta"]["added"]) == 14
    assert all(r["status"] == "hard" and r["name_a"] and r["name_b"] for r in first["affected"])
    assert len(close["delta"]["changed"]) == len(far["delta"]["resolved"]) == 14
    assert far["path_status"] == "BLOCKED" and far["end_status"] == "CLEAR"
    assert not motion.is_current(first["target_id"]) and not motion.is_current(close["target_id"])
    with pytest.raises(RuntimeError, match="stale"):
        motion.settle(first["target_id"])
    target, rows = motion.settle()
    assert not rows and target.context()["target_id"] == far["target_id"]
    assert not motion.can_commit(1000.)
    with pytest.raises(RuntimeError):
        motion.commit(1000.)
    assert demo.revision == 0 and demo.committed_offset_mm() == 0.


def test_repeat_release_settles_once_and_cannot_reuse_the_previous_evidence(demo, monkeypatch):
    motion = start(demo)
    original = fc.LayoutTrial.settle
    calls = []

    def collect(trial, target_id, **kw):
        calls.append(target_id)
        return original(trial, target_id, **kw)

    monkeypatch.setattr(fc.LayoutTrial, "settle", collect)
    for distance, status in ((215., "hard"), (190., "clearance"), (210., "contact")):
        reply, frame = motion.preview(distance)
        assert frame["end_status"] == reply.status == "BLOCKED"
        target, rows = motion.settle()
        assert motion.settle(frame["target_id"])[0] is target
        assert len(rows) == 14
        for row in rows:
            assert row["complete"] and row["status"] == status
            assert row["pose_kind"] == "target" and row["target_id"] == frame["target_id"]
            if distance == 215.:
                assert row["overlap_m3"] == pytest.approx(96.337e-6, abs=1e-9)
            else:
                assert row["shortfall_m"] == pytest.approx(.005 if distance == 190. else .025)
        assert not motion.can_commit(distance)
    assert len(calls) == len(set(calls)) == 3


def test_clear_target_needs_release_then_explicit_commit_and_new_revision(demo):
    motion = start(demo)
    reply, frame = motion.preview(50.)
    assert reply.status == frame["end_status"] == "CLEAR"
    assert not motion.can_commit(50.)
    with pytest.raises(RuntimeError):
        motion.commit(50.)
    assert not motion.settle()[1] and motion.can_commit(50.)
    assert not motion.can_commit(50.001)
    with pytest.raises(RuntimeError):
        motion.commit(50.001)
    old = frame["target_id"]
    motion.preview(50.)  # identical slider value, different target token
    assert not motion.can_commit(50.)
    motion.settle()
    assert not motion.can_commit(50., old)
    assert motion.commit(50.).status == "ACCEPTED"
    assert demo.revision == 1 and not motion.can_commit(50.)
    with pytest.raises(RuntimeError, match="stale"):
        motion.preview(0.)
    current = Motion(demo, capture(demo))
    current.preview(180.)
    current.settle()
    current.cancel()
    assert demo.committed_offset_mm() == pytest.approx(50.)
    assert demo.revision == 1 and not current.can_commit(180.)
    assert not demo.check_plant().rows


def test_cancel_revokes_stale_release_and_resets_delta_baseline(demo):
    motion = start(demo)
    motion.preview(215.)
    motion.cancel()
    assert motion.target_id is None
    with pytest.raises(RuntimeError, match="missing"):
        motion.settle()
    _, f = motion.preview(180.)
    assert not f["delta"]["resolved"] and f["delta_from_target_id"] is None
    motion.settle()
    assert motion.can_commit(180.)
    motion.cancel()
    assert not motion.can_commit(180.)
    assert demo.revision == 0


def test_rule_update_and_scene_reopen_invalidate_old_targets(demo):
    motion = start(demo)
    motion.preview(180.)
    motion.settle()
    assert motion.can_commit(180.)
    assert demo.set_rule(fab.STRUCT, fab.PIPE, 40.).status == "UPDATED"
    assert not motion.can_commit(180.)
    with pytest.raises(RuntimeError, match="stale"):
        motion.settle()
    current = Motion(demo, capture(demo))
    reply, frame = current.preview(180.)
    assert reply.status == frame["end_status"] == "BLOCKED"
    assert len(current.settle()[1]) == 14
    assert demo.revision == 1
    before = start(demo, "review")
    before.preview(.4)
    before.settle()
    assert before.can_commit(.4)
    demo.reset()
    assert demo.revision == 0 and not before.can_commit(.4)
    with pytest.raises(RuntimeError, match="stale"):
        before.preview(.4)


def test_unproven_path_does_not_inherit_clear_endpoint_permission(demo):
    motion = start(demo, "review")
    reply, frame = motion.preview(.5)
    assert reply.status == "REVIEW" and not reply.stop_mm
    assert frame["end_status"] == "CLEAR"
    assert motion.settle()[1] == []
    assert not motion.can_commit(.5)
    with pytest.raises(RuntimeError):
        motion.commit(.5)
    motion.preview(200.)
    row, = motion.settle()[1]
    assert row["overlap_m3"] == pytest.approx(.2)
    assert not motion.can_commit(200.) and demo.revision == 0


def test_instrument_slider_moves_only_the_foreign_pipe_on_minus_x(demo):
    motion = start(demo, "instrument")
    i, = demo.scenario.subject
    fixed, pipe = demo.pose(ctl.INSTRUMENT), demo.pose(i)
    p, frame = motion.preview(900.)
    assert frame["moved_ids"] == [i] and p.status == "BLOCKED"
    target, rows = motion.settle()
    assert len(rows) == 1 and rows[0]["shortfall_m"] == pytest.approx(.7)
    assert target._scene.transform(i)[0, 3] == pytest.approx(pipe[0, 3] - .9)
    motion.preview(199.)
    motion.settle()
    assert motion.commit(199.).status == "ACCEPTED"
    np.testing.assert_array_equal(demo.pose(ctl.INSTRUMENT), fixed)
    assert demo.pose(i)[0, 3] == pytest.approx(pipe[0, 3] - .199)


def test_rejected_update_revokes_previous_authorization(demo):
    motion = start(demo, "review")
    for value in (True, np.inf, np.nan, "0.4"):
        motion.preview(.4)
        motion.settle()
        assert motion.can_commit(.4)
        with pytest.raises(ValueError, match="finite"):
            motion.preview(value)
        assert not motion.can_commit(.4)
    assert demo.revision == 0


def test_unrelated_violations_remain_in_plant_but_out_of_target_rows(demo):
    sc = demo.open("review")
    # Add an unrelated colliding pair far from the slider. Its IDs must stay
    # in the plant inventory without turning the clear target into a blocker.
    for x in (9., 9.1):
        sc.model.place("box", shapes.xform((x, 0., 0.)), 0, tag="remote")
    scene = sc.model.build()
    sc.editor = fc.Editor(scene)
    sc.reference = scene.fork(protect_margins=True)
    sc.reference.check_all()
    motion = Motion(demo, capture(demo))
    _, frame = motion.preview(200.)
    assert frame["before_count"] == 1 and frame["after_count"] == 2
    assert [(r["a"], r["b"]) for r in motion.settle()[1]] == [(0, 1)]
    _, frame = motion.preview(.4)
    assert frame["after_count"] == 1 and frame["end_status"] == "CLEAR"
    assert not motion.settle()[1]
    assert motion.commit(.4).violations == 1
    assert [(r["a"], r["b"]) for r in demo.check_plant().rows] == [(2, 3)]


def test_newer_target_supersedes_details_even_during_measurement(demo, monkeypatch):
    import motion as module

    gesture = start(demo, "review")
    gesture.preview(200.)
    original = module.detail_rows

    def supersede(*args, **kwargs):
        result = original(*args, **kwargs)
        gesture.preview(.4)
        return result

    with monkeypatch.context() as m:
        m.setattr(module, "detail_rows", supersede)
        with pytest.raises(RuntimeError, match="stale"):
            gesture.settle()
    assert not gesture.can_commit(.4)
    assert not gesture.settle()[1]
    assert gesture.can_commit(.4)
