"""A whole-plant finding can lead to a checked Layout or a design restoration."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import controller as ctl  # noqa: E402
from inspection import Inspector  # noqa: E402
from motion import Motion  # noqa: E402
import repairs  # noqa: E402

# Scripted inputs only. No editor module imports this table.
EXAMPLES = {
    13692: (4000, 0, 0),          # machine by the stairs
    13833: (0, 1600, 0),          # one cart affects both a tool and its workspace
    13620: (200, 0, 0),           # restore the service gap
    12579: (5000, 0, 0),          # pump below a precision tool
    13625: (200, 0, 0),           # crate touching a tool
    25483: (-15000, 1650, 0),     # stage a duplicate, never delete it
    25484: (0, 1600, 0),          # escape route
    25485: (0, 1600, -1000),      # also lower the suspended box
}


@pytest.fixture(scope="module")
def demo():
    return ctl.Demo(keep_geometry=True)


@pytest.fixture
def inspection(demo):
    demo.open("injected")
    return Inspector(demo)


def by_pair(rows):
    return {(r["a"], r["b"]): r for r in rows}


def statuses(rows):
    return {pair: row["status"] for pair, row in by_pair(rows).items()}


def test_choices_cover_all_findings_and_protect_fixed_sides(demo, inspection):
    rows = inspection.scan()["rows"]
    assert len(rows) == 12
    fixed, move, restore = set(), set(), set()
    for row in rows:
        choices = repairs.choices(demo, row)
        assert tuple(c.body for c in choices) == (row["a"], row["b"])
        assert any(c.kind == "restore" or c.body in EXAMPLES for c in choices)
        for c in choices:
            if c.kind == "fixed":
                assert c.note and not c.roots
                with pytest.raises(ValueError):
                    demo.select_conflict(row, c.body)
                fixed.add(c.body)
            elif c.kind == "restore":
                assert c.roots == (demo.scenario.editor.owner(c.body),)
                with pytest.raises(ValueError):
                    demo.select_conflict(row, c.body)
                restore.add(c.body)
            else:
                assert c.kind == "move"
                move.add(c.body)
    assert fixed == {220, 420, 3272, 11496, 13627, 15227, 15231}
    assert restore == {11682, 11698, 11735}
    assert move == set(EXAMPLES) | {13616, 13626, 13638, 13677, 13703}
    assert not demo.members() and demo.revision == 0


def test_choices_require_a_current_committed_pair(demo, inspection):
    row, = inspection.scan("equipment_structure")["rows"]
    assert repairs.choices(demo, row)[1].roots == (13692,)
    for invalid in (None, dict(row, a=220), dict(row, scene_id="clean"),
                    dict(row, scope="pair"), dict(row, scope="layout"),
                    dict(row, pose_kind="target"), dict(row, pose_kind="alternative")):
        assert not repairs.choices(demo, invalid)
    for body, kind in ((11496, "fixed"), (13692, "restore"), (True, "move")):
        with pytest.raises(ValueError):
            repairs.for_body(demo, row, body, kind)
    with pytest.raises(ValueError):
        demo.select_conflict(row, 13833)
    demo.reset()  # same IDs and revision, different editor
    assert demo.revision == row["revision"]
    assert not repairs.choices(demo, row)


def test_switch_subject_revokes_motion_and_carries_only_linked_services(demo, inspection):
    rows = by_pair(inspection.scan()["rows"])
    pair = rows[13616, 13620]
    demo.select_conflict(pair, 13620)
    assert demo.members() == (13620,)  # services already at the designed position
    old = Motion(demo, inspection.snapshot, layout=True)
    reply, _ = old.preview(200)
    old.settle()
    assert old.can_commit(200)
    demo.select_conflict(pair, 13616)
    assert demo.members() == (13616, 13617, 13618, 13619)
    assert demo.revision == 0 and not demo.is_current(reply)
    with pytest.raises(RuntimeError):
        old.commit(200)
    for body, target in demo.targets_xyz((120, -300, 50)).items():
        np.testing.assert_allclose(target[:3, 3] - demo.pose(body)[:3, 3], (.12, -.3, .05))
    demo.select_conflict(rows[12579, 13677], 13677)
    assert demo.members() == tuple(range(13677, 13684))


def test_pipe_preview_is_read_only_and_expires_on_selection_or_commit(demo, inspection):
    rows = by_pair(inspection.scan()["rows"])
    row = rows[420, 11698]
    before = demo.pose(11698).copy()
    proposal = repairs.pipe_preview(demo, inspection.snapshot, row, 11698)
    assert proposal["pipe"] == 11697 and proposal["after_count"] == 11
    assert proposal["snapshot"].context()["pose_kind"] == "alternative"
    assert not np.array_equal(proposal["poses"][11698], before)
    for mixed in (dict(proposal, pipe=11682), dict(proposal, pair=(220, 11682)),
                  dict(proposal, snapshot=inspection.snapshot)):
        with pytest.raises(ValueError):
            repairs.commit_pipe(demo, mixed)
    with pytest.raises(ValueError):
        repairs.pipe_preview(demo, proposal["snapshot"], row, 11698)
    demo.select_conflict(rows[13626, 13833], 13833)
    with pytest.raises(ValueError):
        repairs.commit_pipe(demo, proposal)
    assert demo.revision == 0 and len(demo.check_plant().rows) == 12
    np.testing.assert_array_equal(demo.pose(11698), before)
    fresh = repairs.pipe_preview(demo, inspection.snapshot, row, 11698)
    repairs.commit_pipe(demo, fresh)
    with pytest.raises(ValueError):
        repairs.commit_pipe(demo, fresh)
    assert not repairs.choices(demo, rows[13626, 13833])
    assert demo.revision == 1 and len(demo.check_plant().rows) == 11


@pytest.mark.parametrize("reverse", [False, True])
def test_fix_every_finding_without_losing_unrelated_violations(demo, inspection, reverse):
    # Exercise both entry points for the cart. Moving it once must resolve both rows.
    order = [13692, 11682, 13833, 13620, 12579, 11698, 13625, 25483, 11735, 25484, 25485]
    expected = statuses(demo.check_plant().rows)
    assert len(expected) == 12
    for revision, body in enumerate(reversed(order) if reverse else order):
        rows = by_pair(inspection.scan()["rows"])
        assert statuses(rows.values()) == expected
        affected = {pair for pair in expected if body in pair}
        assert len(affected) == (2 if body == 13833 else 1)
        row = rows[max(affected) if reverse else min(affected)]
        for pair in affected:
            del expected[pair]
        if body in EXAMPLES:
            demo.select_conflict(row, body)
            offset = EXAMPLES[body]
            motion = Motion(demo, inspection.snapshot, layout=True)
            reply, frame = motion.preview_xyz(offset)
            assert reply.status == "CLEAR" and not frame["path_checked"]
            assert frame["after_count"] == len(expected)
            assert not motion.can_commit_xyz(offset)
            assert not motion.settle()[1] and motion.can_commit_xyz(offset)
            assert demo.revision == revision
            assert motion.commit_xyz(offset).status == "ACCEPTED"
        else:
            preview = repairs.pipe_preview(demo, inspection.snapshot, row, body)
            assert preview["after_count"] == len(expected) and demo.revision == revision
            members = repairs.commit_pipe(demo, preview)
            assert set(members) == set(preview["poses"]) and len(members) == 15
            for i in members:
                np.testing.assert_array_equal(demo.pose(i), demo._base.xf[i])
        assert demo.revision == revision + 1
        assert statuses(demo.check_plant().rows) == expected
        inspection = Inspector(demo)
    assert not expected and not inspection.scan()["rows"]
