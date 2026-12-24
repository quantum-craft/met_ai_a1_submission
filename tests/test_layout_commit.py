"""Design placement and swept moves share endpoint checks, never path permissions."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import fabclash as fc
from fabclash.shapes import box, xform


def pose(x=0., y=0., z=0.):
    return xform((x, y, z))


def boxes(*xs, gap=0., subdiv=1):
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*box(subdiv=subdiv)))
    s.set_rule(0, 0, gap)
    for x in xs:
        s.add_instance(m, pose(x))
    return s


def states(scene):
    return {(r["a"], r["b"]): r["status"] for r in fc.clash_table(scene)}


def test_layout_can_clear_penetration_without_approving_the_path():
    source = boxes(0, .5, 4, 10, 10.5)
    ed = fc.Editor(source)
    assert states(ed) == {(0, 1): "hard", (3, 4): "hard"}
    goals = {0: pose(6)}
    for repair in (False, True):
        assert ed.commit(0, goals, repair=repair)["status"] == "BLOCKED"
    assert ed.commit_layout(0, goals) == dict(
        status="ACCEPTED", revision=1, path_checked=False, resolved=1, clashes=1)
    assert states(ed) == {(3, 4): "hard"}
    np.testing.assert_array_equal(source.transform(0), pose())

    # A later Move still cannot cross the obstacle, even with a clear endpoint.
    assert ed.commit(1, {0: pose(-3)})["status"] == "BLOCKED"
    assert ed.commit_layout(1, {0: pose(-3)})["status"] == "ACCEPTED"
    assert ed.commit(2, {2: pose(5)})["status"] == "ACCEPTED"
    assert ed.commit_layout(3, {0: pose(5)})["status"] == "BLOCKED"
    assert ed.commit(3, {0: pose(-4)})["status"] == "ACCEPTED"
    assert [ed.transform(i)[0, 3] for i in range(5)] == [-4, .5, 5, 10, 10.5]
    full = ed.snapshot()
    full.check_all(fc.Options())
    assert states(ed) == states(full) == {(3, 4): "hard"}


def test_partial_improvement_and_new_margin_violation_are_both_refused():
    ed = fc.Editor(boxes(0, .5, 4, gap=.25))
    for x, pair in ((-.4, (0, 1)), (2.9, (0, 2))):
        assert ed.commit_layout(0, {0: pose(x)}) == dict(
            status="BLOCKED", revision=0, path_checked=False, reason="endpoint", pairs=[pair])
        assert states(ed) == {(0, 1): "hard"}
        np.testing.assert_array_equal(ed.transform(0), pose())


def test_simultaneous_placements_recheck_each_other_and_allow_a_swap():
    ed = fc.Editor(boxes(0, 4))
    assert ed.commit_layout(0, {1: pose(2), 0: pose(2.5)})["pairs"] == [(0, 1)]
    assert [ed.transform(i)[0, 3] for i in (0, 1)] == [0, 4]
    swap = {0: pose(4), 1: pose()}
    assert ed.commit(0, swap)["status"] == "BLOCKED"
    assert ed.commit_layout(0, swap)["status"] == "ACCEPTED"
    assert [ed.transform(i)[0, 3] for i in (0, 1)] == [4, 0]


def test_named_support_stays_enforced_in_both_directions():
    s = boxes(0)
    s.add_instance(0, pose(z=1))
    ed = fc.Editor(s, supports=[(1, 0)])
    for targets in ({1: pose(z=.999999)}, {0: pose(z=.000001)}):
        assert ed.commit_layout(0, targets) == dict(
            status="BLOCKED", reason="support", revision=0, path_checked=False)
    assert ed.commit_layout(0, {1: pose(z=3), 0: pose(z=2)})["status"] == "ACCEPTED"


def test_group_member_is_rechecked_and_no_invalid_command_can_write():
    s = boxes(0)
    s.add_instance(0, pose(3, 2), group=7)
    s.add_instance(0, pose(3), group=7)
    ed = fc.Editor(s)
    for targets in ({}, {2: pose()}, {1: np.zeros((4, 4))}, {True: pose()}):
        with pytest.raises((ValueError, TypeError)):
            ed.commit_layout(0, targets)
    assert ed.commit_layout(0, {1: pose(0, 2)})["pairs"] == [(0, 2)]
    assert ed.commit_layout(0, {1: pose(-3, 2)})["status"] == "ACCEPTED"
    np.testing.assert_array_equal(ed.transform(2), pose(-3))


def test_unknown_endpoint_requires_review_and_unknown_start_is_not_counted_as_resolved():
    opts = fc.Options(max_visits=1)
    ed = fc.Editor(boxes(0, 3, 8, 9.25, gap=.5, subdiv=4), opts)
    assert states(ed) == {(2, 3): "unknown"}
    assert ed.commit_layout(0, {1: pose(1.25)}) == dict(
        status="REVIEW", revision=0, path_checked=False, reason="endpoint", pairs=[(0, 1)])
    assert ed.commit_layout(0, {1: pose(4)})["clashes"] == 1
    assert ed.commit_layout(1, {3: pose(12)})["resolved"] == 0
    assert states(ed) == {}


def test_layout_rechecks_current_rules_and_inputs_even_after_a_clear_trial():
    ed = fc.Editor(boxes(0, 4))
    trial = fc.LayoutTrial(fc.measurement_snapshot(ed), editor=ed)
    goals = {1: pose(1.25)}
    target = trial.update(goals)
    assert not trial.settle(target["target_id"])[1]
    goals[1][0, 3] = .5
    assert ed.commit_layout(0, goals)["status"] == "BLOCKED"
    ed.set_rule(0, 0, 0, .5)
    assert ed.commit_layout(0, {1: pose(1.25)}) == dict(status="STALE", revision=1, path_checked=False)
    assert ed.commit_layout(1, {1: pose(1.25)})["status"] == "BLOCKED"
    assert ed.revision == 1 and ed.transform(1)[0, 3] == 4


def test_move_and_layout_cannot_both_consume_the_same_revision():
    ed = fc.Editor(boxes(0, 4))
    with ThreadPoolExecutor(2) as pool:
        move = pool.submit(ed.commit, 0, {0: pose(1)})
        layout = pool.submit(ed.commit_layout, 0, {1: pose(-2)})
    assert sorted([move.result()["status"], layout.result()["status"]]) == ["ACCEPTED", "STALE"]
    assert ed.revision == 1
    assert [ed.transform(i)[0, 3] for i in (0, 1)] in ([1, 4], [0, -2])
