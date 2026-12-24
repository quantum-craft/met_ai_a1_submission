"""Undo restores a recorded design, including any unresolved or blocked pairs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes

ROOT = Path(__file__).resolve().parents[1]
WORKSHOP = ROOT / "examples/plants/workshop.json"
sys.path.insert(0, str(ROOT / "examples/interview"))
import controller as ctl  # noqa: E402
from inspection import Inspector  # noqa: E402
from motion import Motion  # noqa: E402


def pose(x, yaw=0.):
    return shapes.xform((x, 0., 0.), (0., 0., yaw))


def boxes(*xs, subdiv=1):
    scene = fc.Scene()
    mesh = scene.add_mesh(fc.Mesh(*shapes.box(subdiv=subdiv)))
    for x in xs:
        scene.add_instance(mesh, pose(x))
    return scene


def test_history_rechecks_original_interference_without_authorizing_transport():
    ed = fc.Editor(boxes(0, .5, 4, 10, 10.5))
    poses = {0: pose(6, .37)}
    assert ed.commit(0, poses)["status"] == "BLOCKED" and not ed.can_undo
    assert ed.commit_layout(0, poses)["status"] == "ACCEPTED"
    target = ed.transform(0)
    poses[0][:] = np.nan
    assert ed.undo(1) == dict(status="ACCEPTED", action="layout", revision=2,
                              ids=(0,), path_checked=False, clashes=2, verdict="BLOCKED")
    np.testing.assert_array_equal(ed.transform(0), pose(0))
    assert ed.commit(2, {0: target})["status"] == "BLOCKED"
    assert ed.can_redo and ed.redo(2)["clashes"] == 1
    np.testing.assert_array_equal(ed.transform(0), target)
    assert ed.commit(3, {0: pose(-4)})["status"] == "BLOCKED"


def test_unresolved_history_is_review():
    s = boxes(8, 9.25, subdiv=4)
    s.set_rule(0, 0, .5)
    ed = fc.Editor(s, fc.Options(max_visits=1))
    assert ed.commit_layout(0, {1: pose(12)})["status"] == "ACCEPTED"
    assert ed.undo(1)["verdict"] == "REVIEW"
    assert ed.redo(2)["verdict"] == "CLEAR"


def test_restore_replays_every_child_even_when_the_root_stays_put():
    s = boxes(3.5)
    s.add_instance(0, pose(0), group=55)
    s.add_instance(0, pose(3), group=55)
    ed = fc.Editor(s, assembly_designs={1: {1: pose(0), 2: pose(6)}}, movable_roots=[1])
    assert ed.restore_assembly(0, 1)["status"] == "CLEAR" and not ed.can_undo
    assert ed.restore_assembly(0, 1, commit=True)["status"] == "ACCEPTED"
    assert ed.commit(1, {1: pose(1)})["status"] == "ACCEPTED"
    assert ed.undo(2)["action"] == "move"
    restored = ed.undo(3)
    assert restored["action"] == "restore" and restored["ids"] == (1, 2)
    assert restored["verdict"] == "BLOCKED"
    np.testing.assert_array_equal(ed.transform(2), pose(3))
    assert ed.redo(4)["verdict"] == "CLEAR"
    assert ed.redo(5)["action"] == "move"
    # Ordinary moves must still update the spare and use the new member offset.
    assert ed.commit(6, {1: pose(2)})["status"] == "ACCEPTED"
    np.testing.assert_array_equal(ed.transform(2), pose(8))


def test_only_successful_changes_cut_history_and_rules_invalidate_both_stacks():
    ed = fc.Editor(boxes(0, 4))
    assert ed.undo(0)["status"] == "EMPTY" and ed.revision == 0
    assert ed.commit(0, {0: pose(1)})["status"] == "ACCEPTED"
    assert ed.commit_layout(1, {0: pose(2)})["status"] == "ACCEPTED"
    assert ed.undo(1)["status"] == "STALE" and not ed.can_redo
    assert ed.undo(2)["status"] == "ACCEPTED"
    assert ed.preview(3, {0: pose(-2)})["status"] == "CLEAR"
    assert ed.commit_layout(3, {0: pose(4)})["status"] == "BLOCKED"
    assert ed.can_undo and ed.can_redo
    assert ed.commit(3, {0: pose(-1)})["status"] == "ACCEPTED"
    assert ed.redo(4)["status"] == "EMPTY"
    assert ed.undo(4)["status"] == "ACCEPTED"
    with pytest.raises(ValueError):
        ed.set_rule(5, 0, 0, -1.)
    assert ed.can_undo and ed.can_redo
    assert ed.set_rule(5, 0, 0, .75)["status"] == "UPDATED"
    assert not ed.can_undo and not ed.can_redo
    assert ed.redo(5)["status"] == "STALE"
    assert ed.undo(6)["status"] == "EMPTY"


def test_history_is_serialized_and_does_not_consume_a_failed_rescan(monkeypatch):
    ed = fc.Editor(boxes(0, 4))
    ed.commit(0, {0: pose(1)})

    def fail(*_):
        raise RuntimeError("simulated failure")

    with monkeypatch.context() as context:
        context.setattr(fc.Scene, "check_all", fail)
        with pytest.raises(RuntimeError, match="simulated failure"):
            ed.undo(1)
    assert ed.revision == 1 and ed.can_undo and not ed.can_redo
    np.testing.assert_array_equal(ed.transform(0), pose(1))
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(ed.undo, (1, 1)))
    assert sorted(r["status"] for r in results) == ["ACCEPTED", "STALE"]
    assert ed.revision == 2 and ed.can_redo and not ed.can_undo


def test_history_follows_the_plant_across_subjects_but_not_a_reload(tmp_path):
    data = json.loads(WORKSHOP.read_text())
    data["objects"].reverse()
    for i, obj in enumerate(data["objects"]):
        obj["id"] = f"ref-{i}"
    path = tmp_path / "alternate.json"
    path.write_text(json.dumps(data))
    demo = ctl.Demo(plant=path)
    sc = demo.scenario
    child = sc.model.cls.index(fab.TOOL)
    device = sc.model.cls.index(fab.PRECISION)
    demo.select_object(child)
    assert sc.anchor == child and sc.subject[0] != child
    start = demo.poses()
    committed = demo.commit_xyz((0, 0, 1000))
    assert committed.status == "ACCEPTED"
    end = demo.poses()
    demo.select_object(child)
    home = demo.home_xyz_mm()
    assert demo.undo(1, epoch=committed.epoch)["status"] == "STALE"
    assert demo.undo(1)["status"] == "STALE"
    assert set(demo.undo(1, epoch=demo.epoch)["ids"]) == set(start)
    assert demo.home_xyz_mm() == home and demo.committed_xyz_mm() == (0., 0., -1000.)
    for i, xf in demo.poses().items():
        np.testing.assert_array_equal(xf, start[i])
    demo.select_object(device)
    motion = Motion(demo, Inspector(demo).snapshot, layout=True)
    motion.preview(2000)
    motion.settle()
    assert motion.can_commit(2000)
    assert demo.redo(2, epoch=demo.epoch)["verdict"] == "BLOCKED"
    assert not motion.can_commit(2000)
    for i, xf in end.items():
        np.testing.assert_array_equal(sc.reference.transform(i), xf)
        np.testing.assert_array_equal(demo.pose(i), xf)
    assert len(demo.check_plant().rows) == 1
    old_epoch = demo.epoch
    demo.reset()
    assert not demo.can_undo and not demo.can_redo
    assert demo.undo(0, epoch=old_epoch)["status"] == "STALE"


def test_active_anchor_is_rebased_when_group_internal_offsets_change():
    demo = ctl.Demo(plant=WORKSHOP)
    model = fab.FabModel()
    model.add_mesh("pipe", shapes.box())
    for x in (0, 3):
        model.place("pipe", pose(x), fab.PIPE, group=11)
    editor = fc.Editor(model.build(), assembly_designs={0: {0: pose(0), 1: pose(6)}})
    demo._activate(ctl.Scenario("plant", model, [], np.array([1., 0., 0.]), editor=editor,
                                links={0: (0,)}))
    editor.restore_assembly(0, 0, commit=True)
    demo.select_object(1)
    assert demo.home_xyz_mm() == (6000., 0., 0.)
    assert demo.undo()["ids"] == (0, 1)
    assert demo.home_xyz_mm() == (3000., 0., 0.)
    assert demo.committed_xyz_mm() == (0., 0., 0.)
    assert demo.redo()["action"] == "restore"
    assert demo.home_xyz_mm() == (6000., 0., 0.)
