"""Comparisons are read-only, scope-bound and valid only for a released target."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "interview"))
import controller as ctl  # noqa: E402
import inspection  # noqa: E402
from layout_compare import compare_preview, _changes  # noqa: E402
from motion import Motion  # noqa: E402


def external(tmp_path, reverse=False, *, layout=True):
    data = dict(name="Different warehouse", units="m", meshes={"unit": {"box": [1, 1, 1]}})
    data["objects"] = [
        dict(id="left", role="structure", mesh="unit", position=[0, 0, 0]),
        dict(id="right", role="structure", mesh="unit", position=[4, 0, 0]),
        dict(id="cart", role="tool", mesh="unit", position=[.9, 0, 0], group="line", movable=True),
        dict(id="linked", role="power", mesh="unit", position=[.9, 3, 0], group="line", movable=True),
        dict(id="fixture", role="tool", mesh="unit", position=[4, 3, 0]),
        dict(id="old", role="structure", mesh="unit", position=[0, 0, 9]),
        dict(id="other", role="precision", mesh="unit", position=[.8, 0, 9]),
    ]
    if reverse:
        data["objects"].reverse()
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data))
    d = ctl.Demo(plant=path)
    ids = d.scenario.plant.ids
    d.select_object(ids["linked"])
    m = Motion(d, inspection.Inspector(d).snapshot, layout=layout)
    return d, ids, m


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("scope", ["all", "equipment_structure"])
def test_arbitrary_group_and_scoped_changes(tmp_path, reverse, scope):
    d, ids, m = external(tmp_path, reverse)

    def pair(a, b):
        return tuple(sorted((ids[a], ids[b])))

    origin = d.poses()
    m.preview_xyz((1100., 0., 0.))
    _, frame = m.preview_xyz((2350., 0., 0.))
    m.settle()
    r = compare_preview(m, frame["target_id"], scope)
    assert r["resolved"] == [pair("cart", "left")]  # relative to committed, not to previous drag
    assert r["persisting"] == [pair("other", "old")]
    assert r["pending"] == []
    added = [pair("cart", "right")]
    if scope == "all":
        added.append(pair("linked", "fixture"))
    assert r["added"] == sorted(added)
    assert r["scope"] == r["after"]["scope"] == r["before"]["scope"] == scope
    assert set(origin) == set(r["poses"]) == {ids["cart"], ids["linked"]}
    for i in origin:
        np.testing.assert_allclose(r["poses"][i][:3, 3] - origin[i][:3, 3], (2.35, 0, 0))
        np.testing.assert_array_equal(d.pose(i), origin[i])
    assert r["base"] is m.snapshot and r["snapshot"] is m.settle()[0]
    assert not r["path_checked"] and d.revision == 0
    assert not m.can_commit_xyz(frame["xyz_mm"])
    for key, side in (("base", "before"), ("snapshot", "after")):
        for row in r[side]["rows"]:
            poses, selected = inspection.selected(r[key], row)
            assert set(poses) == {selected["a"], selected["b"]}


@pytest.mark.parametrize("layout", [False, True])
def test_comparison_cannot_release_or_approve_a_target(tmp_path, layout):
    d, ids, m = external(tmp_path, layout=layout)
    xyz = (1100., 0., 0.)
    _, frame = m.preview_xyz(xyz)
    with pytest.raises(RuntimeError, match="unsettled"):
        compare_preview(m, frame["target_id"])
    assert not m.can_commit_xyz(xyz)
    m.settle()
    assert m.can_commit_xyz(xyz) == layout  # blocked start only prevents Move
    with pytest.raises(ValueError, match="scope"):
        compare_preview(m, frame["target_id"], "visible")
    result = compare_preview(m, frame["target_id"])
    assert not result["path_checked"]
    assert not result["added"] and len(result["resolved"]) == 1
    assert d.revision == 0 and m.can_commit_xyz(xyz) == layout
    if layout:
        assert m.commit_xyz(xyz).status == "ACCEPTED"
    else:
        m.cancel()
    with pytest.raises(RuntimeError, match="stale"):
        compare_preview(m, frame["target_id"])


def test_stale_replaced_target_subject_or_scene(tmp_path):
    d, ids, m = external(tmp_path)
    old = m.preview_xyz((1100., 0., 0.))[1]
    m.settle()
    new = m.preview_xyz((1200., 0., 0.))[1]
    m.settle()
    with pytest.raises(RuntimeError, match="stale"):
        compare_preview(m, old["target_id"])
    d.select_object(ids["cart"])
    with pytest.raises(RuntimeError, match="stale"):
        compare_preview(m, new["target_id"])
    d.reset()
    with pytest.raises(RuntimeError, match="stale"):
        compare_preview(m, new["target_id"])


def test_unresolved_on_either_side_excludes_even_unlisted_pending_pairs():
    before = dict(rows=[dict(a=0, b=1), dict(a=2, b=3)], pending_pairs=[(0, 1)])
    after = dict(rows=[dict(a=2, b=3), dict(a=4, b=5)], pending_pairs=[(2, 3), (4, 5), (6, 7)])
    assert _changes(before, after) == dict(
        added=[], persisting=[], resolved=[], pending=[(0, 1), (2, 3), (4, 5), (6, 7)])
