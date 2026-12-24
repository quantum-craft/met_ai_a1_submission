"""End-to-end controller checks independent of the built-in plant and GUI."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path[:0] = [str(EXAMPLES), str(EXAMPLES / "interview")]

import controller as ctl  # noqa: E402
from inspection import Inspector  # noqa: E402
from motion import Motion  # noqa: E402
import repairs  # noqa: E402
from verify_generality import generate, verify, verify_irregular  # noqa: E402


@pytest.mark.parametrize("seed", [107, 15231, 83125])
def test_one_to_many_nonbox_in_rotated_frame(tmp_path, seed):
    result = verify_irregular(tmp_path / "rotated.json", seed)
    assert result["findings"] == 3 and result["fixed_pairs"] == 2


def test_randomized_instances_from_json(tmp_path):
    # Independent of the seed used for the manual demonstration.
    scene, gaps = generate(seed=30749)
    path = tmp_path / "other.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    result = verify(path, gaps)
    assert result["objects"] == 10000 and result["editable_pairs"] == 1000
    assert result["measured_gaps"] == 4400
    assert (result["overlap_locations"], result["shortfalls"]) == (600, 400)
    assert (result["remaining_after_one"], result["remaining_after_batch"]) == (999, 0)


@pytest.fixture
def unrelated(tmp_path, monkeypatch):
    # Use names that also occur in examples. Selection must follow this file.
    def unexpected_fixture(*args, **kwargs):
        pytest.fail("an external plant must not require the built-in factory")

    monkeypatch.setattr(ctl.fab, "make_fab", unexpected_fixture)
    asset = {"box": [1, 1, 1]}
    shape = {"vertices": [[0, 0, 0], [.3, 0, 0], [0, .3, 0], [0, 0, .3]],
             "triangles": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]}
    objects = [
        dict(id="anchor", mesh="cube", role="pipe", position=[7, 0, 0],
             group="duct", movable=True),
        dict(id="13833", mesh="cube", role="precision", position=[0, 0, 0]),
        # Contained non-root, rotated ninety degrees around Z.
        dict(id="duplicate", mesh="tip", role="pipe", movable=True, group="duct",
             transform=[[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
        dict(id="sample", mesh="cube", role="structure", position=[0, 0, 4], movable=True),
    ]
    path = tmp_path / "plant.json"
    path.write_text(json.dumps(dict(name="injected", units="m", objects=objects,
                                    meshes={"cube": asset, "tip": shape})), encoding="utf-8")
    return ctl.Demo(plant=path, keep_geometry=True)


def test_group_child_selected_from_containment_then_remeasured(unrelated):
    demo = unrelated
    inspection = Inspector(demo)
    row, = inspection.scan()["rows"]
    assert row["geometry"] == "contained"
    assert row["overlap_m3"] == pytest.approx(.3**3 / 6)
    assert [a.kind for a in repairs.choices(demo, row)] == ["fixed", "move"]
    with pytest.raises(ValueError):
        demo.select_conflict(row, 1)
    demo.select_conflict(row, 2)
    assert demo.members() == (0, 2)
    assert demo.scenario.anchor == 2 and demo.home_xyz_mm() == (0., 0., 0.)
    before = demo.poses()
    motion = Motion(demo, inspection.snapshot, layout=True)
    delta = (0., 2000., 0.)
    assert motion.preview_xyz(delta)[0].status == "CLEAR"
    motion.settle()
    assert motion.commit_xyz(delta).status == "ACCEPTED"
    for i, pose in demo.poses().items():
        np.testing.assert_array_equal(pose[:3, :3], before[i][:3, :3])
        np.testing.assert_array_equal(pose[:3, 3] - before[i][:3, 3], [0., 2., 0.])
    assert not repairs.choices(demo, row)
    current = Inspector(demo)
    assert current.scan()["rows"] == []
    assert current.measure_pair(2, 1)["surface_gap_m"] == pytest.approx(1.5)


def test_object_without_finding_and_reopened_ids(unrelated):
    demo = unrelated
    inspection = Inspector(demo)
    row, = inspection.scan()["rows"]
    with pytest.raises(ValueError):
        demo.select_object(1)
    demo.select_object(3)
    motion = Motion(demo, inspection.snapshot)
    delta = (0., 500., 0.)
    assert motion.preview_xyz(delta)[0].status == "CLEAR"
    motion.settle()
    assert motion.can_commit_xyz(delta)
    demo.reset()
    assert demo.revision == 0 and not repairs.choices(demo, row)
    with pytest.raises(RuntimeError):
        motion.commit_xyz(delta)
    with pytest.raises(RuntimeError):
        inspection.measure_pair(0, 3)
    assert repairs.choices(demo, Inspector(demo).scan()["rows"][0])


def test_rigid_reorientation_and_renaming_preserve_all_three_queries(tmp_path):
    """Rotate the entire workshop and the trial motion into arbitrary world axes."""
    source = (EXAMPLES / "plants" / "workshop.json").read_text(encoding="utf-8")
    path = tmp_path / "transformed.json"
    rng = np.random.default_rng(624717)
    for k in range(40):
        data = json.loads(source)
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        rotation[:, 0] *= np.sign(np.linalg.det(rotation))
        origin = rng.uniform(-80, 80, 3)
        for obj in data["objects"]:
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = origin + rotation @ obj.pop("position")
            obj["transform"] = pose.tolist()
            obj["id"] = f"設備-{obj['id']}-{k}"
        rng.shuffle(data["objects"])
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        demo = ctl.Demo(plant=path, keep_geometry=True)
        ids = demo.scenario.plant.ids
        post, unit = ids[f"設備-C-01-{k}"], ids[f"設備-P-01-{k}"]
        before = Inspector(demo)
        row, = before.scan()["rows"]
        assert {row["a"], row["b"]} == {post, unit}
        assert abs(row["overlap_m3"] - .1) < 1e-10
        local = rotation.T @ (np.asarray(row["point_m"]) - origin)
        assert .4 < local[0] < .5 and np.max(np.abs(local[1:])) < .5
        assert {c.body: c.kind for c in repairs.choices(demo, row)} == {post: "fixed", unit: "move"}
        demo.select_conflict(row, unit)
        layout = Motion(demo, before.snapshot, layout=True)
        offset = tuple(2000 * rotation[:, 0])
        assert layout.preview_xyz(offset)[0].status == "CLEAR"
        layout.settle()
        assert layout.commit_xyz(offset).status == "ACCEPTED"
        after = Inspector(demo)
        assert not after.scan()["rows"] and not demo.check_plant().rows
        assert abs(after.measure_pair(unit, post)["surface_gap_m"] - 1.9) < 1e-10
        move = Motion(demo, after.snapshot)
        assert move.preview_xyz(tuple(-3000 * rotation[:, 0]))[0].status == "BLOCKED"
