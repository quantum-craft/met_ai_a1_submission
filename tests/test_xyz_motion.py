"""World-axis editing is independent of Kit, the current camera and slider precision."""
from pathlib import Path
import math
import sys

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import controller as ctl  # noqa: E402
from inspection import Inspector  # noqa: E402
from motion import Motion  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return ctl.Demo()


def motion_for(demo):
    return Motion(demo, Inspector(demo).snapshot)


def test_world_axes_preview_from_home_and_sweep_from_commit(demo):
    sc = demo.open("move")
    members = demo.members()
    assert len(members) == 16
    assert demo.home_xyz_mm() == pytest.approx((132000., 75650., 24000.))
    motion = motion_for(demo)
    for delta, path, count in (
        ((50, 0, 0), "CLEAR", 0),
        ((0, 50, 0), "CLEAR", 0),
        ((50, 50, 0), "CLEAR", 0),
        ((0, 0, 50), "REVIEW", 0),
        ((0, 0, -50), "REVIEW", 2),
        ((215, 0, 0), "BLOCKED", 14),
        ((1000, 0, 0), "BLOCKED", 0),
    ):
        reply, frame = motion.preview_xyz(delta)
        assert reply.xyz_mm == frame["xyz_mm"] == delta
        assert reply.status == frame["path_status"] == path
        assert frame["end_status"] == ("BLOCKED" if count else "CLEAR")
        assert not motion.can_commit_xyz(delta)
        snapshot, rows = motion.settle()
        assert len(rows) == count == len(frame["affected"])
        assert motion.can_commit_xyz(delta) == (path == "CLEAR")
        for i in members:
            pose = snapshot._scene.transform(i)
            np.testing.assert_allclose((pose[:3, 3] - sc.home[i][:3, 3]) * 1000, delta, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(pose[:3, :3], sc.home[i][:3, :3])
        if path == "REVIEW":
            assert reply.stop_xyz_mm is reply.proven_mm is None
        elif path == "BLOCKED":
            assert reply.stop_xyz_mm == pytest.approx((184.995, 0, 0), abs=.002)
        else:
            assert reply.proven_mm == pytest.approx(math.hypot(*delta))
    assert demo.revision == 0
    committed = (50., 50., 0.)
    motion.preview_xyz(committed)
    motion.settle()
    assert not motion.can_commit(50.)  # same projection is not the same target
    assert motion.commit_xyz(committed).status == "ACCEPTED"
    assert demo.committed_xyz_mm() == pytest.approx(committed, abs=1e-10)
    assert not demo.check_plant().rows
    for i in members:
        np.testing.assert_array_equal(sc.reference.transform(i), demo.pose(i))

    # Both axes change, one of them in the negative direction.
    target = (350., -10., 0.)
    reply = demo.preview_xyz(target)
    assert reply.status == "BLOCKED" and reply.offset_mm is reply.stop_mm is None
    fraction = reply.proven_mm / math.dist(committed, target)
    expected = np.array(committed) + fraction * (np.array(target) - committed)
    np.testing.assert_allclose(reply.stop_xyz_mm, expected, atol=1e-9, rtol=0)
    assert 0 < fraction < 1 and demo.revision == 1


def test_foreign_pipe_rail_and_free_xyz_are_world_aligned(demo):
    sc = demo.open("instrument")
    fixed = demo.pose(ctl.INSTRUMENT)
    pipe, = sc.subject
    gesture = motion_for(demo)
    reply, frame = gesture.preview(900.)
    assert reply.xyz_mm == frame["xyz_mm"] == (-900., 0., 0.)
    assert reply.offset_mm == 900.
    assert reply.stop_xyz_mm == pytest.approx((-199.995, 0, 0), abs=.002)
    for delta in ((0, 0, 50), (0, 0, -50), (50, 50, 50)):
        reply, frame = gesture.preview_xyz(delta)
        assert reply.status == frame["end_status"] == "CLEAR"
        assert reply.offset_mm is None and reply.stop_xyz_mm == delta
        assert gesture.settle()[1] == []
        assert gesture.can_commit_xyz(delta)
    assert gesture.commit_xyz((50, 50, 50)).status == "ACCEPTED"
    np.testing.assert_array_equal(demo.pose(ctl.INSTRUMENT), fixed)
    np.testing.assert_allclose(demo.pose(pipe)[:3, 3], sc.home[pipe][:3, 3] + .05, rtol=0, atol=1e-12)


def test_micrometre_target_identity_and_no_op_guard(demo):
    demo.open("move")
    gesture = motion_for(demo)
    values = np.array([0., .001, 0.])
    reply, frame = gesture.preview_xyz(values)
    values[1] = 50.
    assert reply.xyz_mm == frame["xyz_mm"] == (0., .001, 0.)
    gesture.settle()
    assert not gesture.can_commit_xyz(values)
    old_id = frame["target_id"]
    gesture.preview_xyz(reply.xyz_mm)
    gesture.settle()
    assert not gesture.can_commit_xyz(reply.xyz_mm, old_id)
    assert gesture.commit_xyz(reply.xyz_mm).status == "ACCEPTED"
    assert demo.committed_xyz_mm() == pytest.approx(reply.xyz_mm, abs=1e-10)
    gesture = motion_for(demo)
    for same in (demo.committed_xyz_mm(), reply.xyz_mm):
        gesture.preview_xyz(same)
        gesture.settle()
        assert not gesture.can_commit_xyz(same)
        with pytest.raises(RuntimeError):
            gesture.commit_xyz(same)
    gesture.preview_xyz((0, 0, 0))
    gesture.settle()
    assert gesture.commit_xyz((0, 0, 0)).status == "ACCEPTED"
    assert demo.revision == 2 and demo.committed_xyz_mm() == (0., 0., 0.)


def test_bad_vector_or_changed_epoch_cannot_reuse_proof(demo):
    demo.open("review")
    gesture = motion_for(demo)
    delta = (.1, .2, 0.)
    for bad in ((True, 2, 3), ("4", 5, 6), (1, np.inf, 2), (1, np.nan, 2), [1, 2], [[0], [0], [0]]):
        gesture.preview_xyz(delta)
        gesture.settle()
        assert gesture.can_commit_xyz(delta)
        with pytest.raises(ValueError):
            gesture.preview_xyz(bad)
        assert not gesture.can_commit_xyz(delta) and not gesture.can_commit_xyz(bad)
    old = demo.epoch
    demo.reset()
    assert demo.commit_xyz(delta, revision=0, epoch=old).status == "STALE"
    assert demo.commit_xyz(delta, revision=0).status == "STALE"
    with pytest.raises(RuntimeError, match="stale"):
        gesture.preview_xyz(delta)
    assert demo.revision == 0


def compound(monkeypatch, demo, *, supported=False):
    model = fab.FabModel()
    model.add_mesh("cube", shapes.box())
    model.rules = [(0, 0, 0., fc.Policy.ALLOW_CONTACT, False)]
    model.place("cube", shapes.xform((0, 0, 1)), 0, group=4)
    model.place("cube", shapes.xform((2, 0, 1)), 0, group=4)
    model.place("cube", shapes.xform((2, 0, 0) if supported else (2, 2, 1)), 0)
    sc = ctl.Scenario("compound", model, [0], np.array([1., 0., 0.]), supports=((1, 2),) if supported else ())
    monkeypatch.setitem(ctl._BUILDERS, "compound", lambda base: sc)
    return demo.open("compound")


def test_child_collision_and_drift_without_new_clashes(demo, monkeypatch):
    sc = compound(monkeypatch, demo)
    assert demo.members() == (0, 1)
    gesture = motion_for(demo)
    delta = (0., 1800., 0.)
    reply, frame = gesture.preview_xyz(delta)
    assert reply.status == frame["end_status"] == "BLOCKED"
    assert frame["moved_ids"] == [0, 1]
    assert [(r["a"], r["b"]) for r in demo.end_pose_only_xyz(delta)] == [(1, 2)]
    assert [(r["a"], r["b"]) for r in gesture.settle()[1]] == [(1, 2)]
    delta = (60., 45., 20.)
    goals = demo.targets_xyz(delta)
    gesture.preview_xyz(delta)
    preview, rows = gesture.settle()
    assert not rows and gesture.commit_xyz(delta).status == "ACCEPTED"
    for i, pose in demo.poses().items():
        np.testing.assert_array_equal(pose, goals[i])
        np.testing.assert_array_equal(pose, preview._scene.transform(i))
        np.testing.assert_array_equal(pose, sc.reference.transform(i))
    drift = demo.pose(1)
    drift[0, 3] += .001
    sc.reference.move(np.array([1], np.uint32), drift[None])
    assert not fc.clash_table(sc.reference) and not fc.clash_table(sc.editor)
    with pytest.raises(RuntimeError, match="disagree"):
        demo.check_plant()


def test_private_support_checked_for_child_on_every_target(demo, monkeypatch):
    compound(monkeypatch, demo, supported=True)
    gesture = motion_for(demo)
    down = (0., 0., -.01)
    reply, frame = gesture.preview_xyz(down)
    assert reply.status == frame["end_status"] == "BLOCKED"
    assert reply.reason == "support" and not frame["support_ok"] and not frame["path_checked"]
    assert reply.stop_xyz_mm is None
    snap, _ = gesture.settle()
    assert fc.measure_clearance(snap, 1, 2)["reason"] != "authorised_support"
    assert not gesture.can_commit_xyz(down)
    assert demo.commit_xyz(down).reason == "support" and demo.revision == 0
    with pytest.raises(ValueError, match="support"):
        demo.end_pose_only_xyz(down)
    slide = (5., 5., 0.)
    reply, frame = gesture.preview_xyz(slide)
    assert frame["support_ok"] and frame["end_status"] == reply.status == "CLEAR"
    assert not gesture.settle()[1]
    assert gesture.commit_xyz(slide).status == "ACCEPTED"
    assert not demo.check_plant().rows
