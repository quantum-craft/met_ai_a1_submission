"""Movement evidence for mixed sweep results and rotated external plants."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import fabclash as fc
from fabclash import shapes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/interview"))
from controller import Demo, describe


def load(tmp_path, objects, rules=()):
    path = tmp_path / "plant.json"
    data = dict(name="Translation", units="m", meshes={"box": {"box": [1, 1, 1]}},
                objects=objects, rules=list(rules))
    path.write_text(json.dumps(data), encoding="utf8")
    demo = Demo(plant=path)
    demo.select_object(next(i for i, obj in enumerate(objects) if obj.get("movable")))
    return demo


@pytest.mark.parametrize("sampled", [False, True])
def test_start_violation_precedes_future_hit_or_uncertified_path(tmp_path, sampled):
    # The goal itself is legal. Neither a positive advancement bound on another
    # pair nor uncertain floor separation changes the known starting clash.
    objects = [
        dict(id="post", mesh="box", role="structure", position=[2.5, 0, 0]),
        dict(id="cart", mesh="box", role="tool", position=[0, 0, 0], movable=True),
        dict(id="rack", mesh="box", role="structure", position=[0, .9, 0]),
    ]
    if sampled:
        objects[0].update(role="support", position=[0, -.5, -1])
    demo = load(tmp_path, objects, [dict(a="tool", b="support", policy="allow_contact")])
    goal = (0., 0., 2000.) if sampled else (4000., 0., 0.)
    assert not demo.end_pose_only_xyz(goal)
    edit = demo.scenario.editor
    result = edit.preview(0, demo.roots_xyz(goal))
    sweep = result["sweep"]
    if sampled:
        assert not sweep["certified"]
    else:
        assert sweep["certified"] and len(sweep["hits"]["a"]) and sweep["t_safe"] > 0
    assert result["status"] == "BLOCKED"
    for reply in (demo.preview_xyz(goal), demo.commit_xyz(goal)):
        assert (reply.status, reply.reason) == ("BLOCKED", "start violation")
        assert reply.proven_mm is reply.stop_mm is reply.stop_xyz_mm is None
        assert "proven clear" not in describe(reply)
        assert reply.limit.violating and {reply.limit.name_a, reply.limit.name_b} == {"cart", "rack"}
    assert demo.revision == 0 and not demo.can_undo


@pytest.mark.parametrize("also_blocked", [False, True])
def test_unknown_start_is_never_used_as_a_confirmed_violation(also_blocked):
    # The limited traversal cannot settle the first torus pair. The box, if
    # present, still provides conclusive evidence against authorizing a move.
    scene = fc.Scene()
    torus = scene.add_mesh(fc.Mesh(*shapes.torus(1., .3, nu=64, nv=32)))
    scene.set_rule(0, 0, .05)
    scene.add_instance(torus, shapes.xform((0., 0., 1.2), (.4, .2, 0.)))
    scene.add_instance(torus, np.eye(4))
    if also_blocked:
        scene.add_instance(scene.add_mesh(fc.Mesh(*shapes.box())), shapes.xform((1., 0., 0.)))
    editor = fc.Editor(scene, fc.Options(max_visits=20))
    result = editor.commit(0, {1: shapes.xform((2.5, 0., 0.))})
    initial = result["sweep"]["initial"]
    assert fc.STATUS_NAMES[initial["status"][0]] == "unknown" and editor.revision == 0
    if also_blocked:
        assert result["status"] == "BLOCKED"
        assert fc.STATUS_NAMES[initial["status"][result["initial_index"]]] == "hard"
    else:
        assert result["status"] == "REVIEW" and "initial_index" not in result


@pytest.mark.parametrize("layout", [False, True])
def test_reference_replays_one_rotation_normalisation_per_commit(tmp_path, layout):
    pose = shapes.xform((.01, 2., 3.), (.3, .4, np.pi / 5))
    demo = load(tmp_path, [dict(id="skid", mesh="box", role="tool", movable=True,
                               transform=pose.tolist())])
    reference = demo.scenario.reference
    submit = demo.commit_layout_xyz if layout else demo.commit_xyz
    for delta in ((300., 10., 0.), (125., 0., 10.)):
        assert submit(delta).status == "ACCEPTED"
        assert reference is demo.scenario.reference
        np.testing.assert_array_equal(reference.transform(0), demo.pose(0))
    # The mirror comparison must still catch even a one-ULP placement drift.
    changed = demo.pose(0)
    changed[0, 3] = np.nextafter(changed[0, 3], np.inf)
    reference.move(np.array([0], np.uint32), changed[None])
    with pytest.raises(RuntimeError, match="disagree"):
        demo.check_plant()
