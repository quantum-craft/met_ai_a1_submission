"""Whole-assembly design restoration is opt-in and never approves a move."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import fabclash as fc
from fabclash.shapes import box, xform


def pose(x, z=0.):
    return xform((x, 0., z))


def scene(*obstacles, gap=0., subdiv=1):
    s = fc.Scene()
    mesh = s.add_mesh(fc.Mesh(*box(subdiv=subdiv)))
    s.set_rule(0, 0, gap)
    s.add_instance(mesh, pose(0), group=7)
    s.add_instance(mesh, pose(3), group=7)
    for x in obstacles:
        s.add_instance(mesh, pose(x))
    return s


def design(x):
    return {0: {0: pose(0), 1: pose(x)}}


def states(editor):
    return {(r["a"], r["b"]): r["status"] for r in fc.clash_table(editor)}


def test_preview_copies_reference_and_commit_restores_new_rigid_offsets():
    ref = design(6)
    ed = fc.Editor(scene(3.5, 12, 12.5), assembly_designs=ref)
    ref[0][1][0, 3] = 99
    displayed = ed.assembly_design(0)
    displayed[1][0, 3] = 88
    del displayed[0]
    before = {(1, 2): "hard", (3, 4): "hard"}
    assert states(ed) == before
    assert ed.restore_assembly(0, 0) == dict(
        status="CLEAR", revision=0, resolved=1, clashes=1, path_checked=False)
    assert states(ed) == before and ed.transform(1)[0, 3] == 3
    assert ed.restore_assembly(0, 0, commit=True) == dict(
        status="ACCEPTED", revision=1, resolved=1, clashes=1, path_checked=False)
    assert states(ed) == {(3, 4): "hard"}
    assert ed.transform(1)[0, 3] == 6
    assert ed.restore_assembly(1, 0, commit=True) == dict(
        status="BLOCKED", revision=1, reason="unchanged", path_checked=False)

    # Standard commands still take only the root. Subsequent edits replay
    # all restored poses on the spare, including the changed relative offset.
    for cmd in (ed.commit, ed.commit_layout):
        with pytest.raises(ValueError):
            cmd(1, {1: pose(7)})
    assert ed.commit(1, {0: pose(1)})["status"] == "ACCEPTED"
    np.testing.assert_array_equal(ed.transform(1), pose(7))
    assert ed.commit_layout(2, {0: pose(2)})["status"] == "ACCEPTED"
    np.testing.assert_array_equal(ed.transform(1), pose(8))
    full = ed.snapshot()
    full.check_all()
    assert states(ed) == states(full) == {(3, 4): "hard"}


def test_preview_and_commit_recheck_all_members_and_preserve_pending_replay():
    ed = fc.Editor(scene(9), assembly_designs=design(6))
    assert ed.commit_layout(0, {2: pose(6.5)})["status"] == "ACCEPTED"
    for commit in (False, True):
        assert ed.restore_assembly(1, 0, commit=commit) == dict(
            status="BLOCKED", revision=1, reason="endpoint", pairs=[(1, 2)], path_checked=False)
        assert ed.transform(1)[0, 3] == 3 and ed.transform(2)[0, 3] == 6.5
    assert ed.commit_layout(1, {2: pose(9)})["status"] == "ACCEPTED"
    assert ed.restore_assembly(2, 0)["status"] == "CLEAR"
    assert ed.restore_assembly(2, 0, commit=True)["status"] == "ACCEPTED"
    assert ed.transform(1)[0, 3] == 6 and ed.transform(2)[0, 3] == 9

    # A different member is already blocked, even though it stays in place.
    blocked = fc.Editor(scene(.5, 3.5), assembly_designs=design(6))
    assert blocked.restore_assembly(0, 0, commit=True)["pairs"] == [(0, 2)]
    assert blocked.revision == 0 and len(states(blocked)) == 2


def test_changed_rule_invalidates_preview_and_only_one_writer_wins():
    ed = fc.Editor(scene(7.25), assembly_designs=design(6))
    assert ed.restore_assembly(0, 0)["status"] == "CLEAR"
    assert ed.set_rule(0, 0, 0, .5)["status"] == "UPDATED"
    assert ed.restore_assembly(0, 0, commit=True) == dict(status="STALE", revision=1, path_checked=False)
    assert ed.restore_assembly(1, 0, commit=True)["status"] == "BLOCKED"
    assert ed.set_rule(1, 0, 0, 0.)["status"] == "UPDATED"
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(ed.restore_assembly, 2, 0, commit=True)
        b = pool.submit(ed.commit_layout, 2, {0: pose(-2)})
    assert sorted([a.result()["status"], b.result()["status"]]) == ["ACCEPTED", "STALE"]
    assert ed.revision == 3
    assert (ed.transform(0)[0, 3], ed.transform(1)[0, 3]) in ((0, 6), (-2, 1))


def test_unknown_and_named_support_still_veto_restore():
    ed = fc.Editor(scene(7.25, gap=.5, subdiv=4), fc.Options(max_visits=1), assembly_designs=design(6))
    s = scene()
    s.add_instance(0, pose(3, z=-1))
    supported = fc.Editor(s, supports=[(1, 2)], assembly_designs={0: {0: pose(0), 1: pose(3, z=-.001)}})
    for commit in (False, True):
        assert ed.restore_assembly(0, 0, commit=commit) == dict(
            status="REVIEW", revision=0, reason="endpoint", pairs=[(1, 2)], path_checked=False)
        assert supported.restore_assembly(0, 0, commit=commit) == dict(
            status="BLOCKED", revision=0, reason="support", path_checked=False)
        np.testing.assert_array_equal(ed.transform(1), pose(3))
        np.testing.assert_array_equal(supported.transform(1), pose(3))


def test_restore_requires_a_complete_registered_translation_design():
    s = scene(9)
    wrong_row = pose(6)
    wrong_row[3, 0] = .01
    rotated = xform((0, 0, 0), (0, 0, .25))
    for ref in (
        {0: {0: pose(0)}}, {0: {0: pose(0), 1: pose(6), 2: pose(9)}},
        {2: {2: pose(11)}}, {1: design(6)[0]}, {False: design(6)[0]},
        {0: {0: pose(0), np.bool_(True): pose(6)}},
        design(np.nan), design(np.inf), {0: {0: pose(0), 1: np.eye(3)}},
        {0: {0: pose(0), 1: wrong_row}}, {0: {0: pose(0), 1: rotated}},
    ):
        with pytest.raises((TypeError, ValueError)):
            fc.Editor(s, assembly_designs=ref)
    with pytest.raises(ValueError):
        fc.Editor(s).restore_assembly(0, 0, commit=True)
    ed = fc.Editor(s, assembly_designs=design(6))
    with pytest.raises(ValueError):
        ed.assembly_design(1)
    with pytest.raises(TypeError):
        ed.restore_assembly(False, 0)
    with pytest.raises(TypeError):
        ed.restore_assembly(0, False)
    with pytest.raises(TypeError):
        ed.restore_assembly(0, 0, commit="False")
    assert ed.commit_layout(0, {0: rotated})["status"] == "ACCEPTED"
    assert ed.restore_assembly(1, 0, commit=True) == dict(
        status="BLOCKED", revision=1, reason="orientation", path_checked=False)
