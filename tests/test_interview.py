"""The interview demo without a window: every number the presenter quotes is pinned here.

The front ends only display what examples/interview/controller.py returns, so these
tests cover the whole demo except the drawing.  Each test opens its own scenario.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import controller as ctl  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return ctl.Demo("L")


def same_poses(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[i], b[i]) for i in a)


# ----------------------------------------------------------------------------- whole plant
def test_clean_plant_has_no_violation(demo):
    demo.open("clean")
    check = demo.check_plant()
    assert (check.objects, check.triangles) == (25483, 19902056)
    assert check.possible_pairs == 324678903
    assert check.candidates == 23794
    assert check.rows == []


def test_every_planted_error_is_found_pair_by_pair(demo):
    sc = demo.open("injected")
    found = sorted((r["a"], r["b"], r["status"]) for r in demo.check_plant().rows)
    planted = sorted((e["a"], e["b"], e["status"].lower()) for e in sc.expected)
    assert len(planted) == 12
    assert found == planted  # same pairs and same kinds, not just the same count


# ----------------------------------------------------------------------------- the 1 m move
def test_end_pose_is_legal_but_the_path_is_not(demo):
    sc = demo.open("move")
    assert len(sc.subject) == 16
    start = demo.poses()

    # Looking at the end pose alone, the move would be approved.
    assert demo.end_pose_only(1000) == []

    # The path is stopped where a line comes within 25 mm of the slab between two openings.
    r = demo.preview(1000)
    assert (r.status, r.reason) == ("BLOCKED", "near limit")
    assert r.proven_mm == pytest.approx(184.995, abs=0.002)
    assert r.stop_mm == pytest.approx(184.995, abs=0.002)
    assert not r.limit.violating  # near the limit, not yet a violation
    assert r.limit.required_mm == pytest.approx(25.0)
    assert 25.0 < r.limit.distance_mm < 25.02
    assert {r.limit.name_a, r.limit.name_b} == {"slab", "hookup"}  # several lines tie; do not pin the id

    # A refused commit leaves all 16 objects and the revision untouched.
    assert demo.commit(1000).status == "BLOCKED"
    assert demo.revision == 0 and same_poses(demo.poses(), start)


@pytest.mark.parametrize("offset_mm, worst", [(190, "clearance"), (210, "contact"), (215, "hard")])
def test_poses_along_the_way_really_are_violations(demo, offset_mm, worst):
    demo.open("move")
    rows = demo.end_pose_only(offset_mm)
    assert rows and rows[0]["status"] == worst


def test_short_move_commits_and_an_old_command_is_stale(demo):
    demo.open("move")
    assert demo.preview(50).status == "CLEAR"
    r = demo.commit(50)
    assert (r.status, r.based_on, r.revision, r.violations) == ("ACCEPTED", 0, 1, 0)
    assert demo.committed_offset_mm() == pytest.approx(50.0)

    # The same command sent again with the revision it was previewed against.
    stale = demo.commit(50, revision=0, epoch=demo.epoch)
    assert demo.commit(0, revision=0, epoch=demo.epoch).status == "STALE"
    assert stale.status == "STALE" and demo.revision == 1
    assert demo.committed_offset_mm() == pytest.approx(50.0)

    # The read-only copy followed the commit: a full recheck agrees with the editor.
    assert demo.check_plant().rows == []


def test_offsets_are_measured_from_home_not_from_the_current_pose(demo):
    """After committing 50 mm, '180' still means 180 mm from home.  With relative
    offsets it would mean 230 mm, which the 25 mm rule already blocks."""
    demo.open("move")
    home = {i: p.copy() for i, p in demo.scenario.home.items()}
    assert demo.commit(50).status == "ACCEPTED"
    goal = demo.targets(180)
    assert all(np.allclose(goal[i][:3, 3] - home[i][:3, 3], [0.18, 0, 0], atol=1e-12) for i in goal)
    r = demo.preview(180)
    assert r.status == "CLEAR" and r.proven_mm == pytest.approx(130.0)


# ----------------------------------------------------------------------------- a rule changes
def test_rule_change_voids_earlier_previews(demo):
    sc = demo.open("move")
    start = demo.poses()
    before = demo.preview(180)
    assert before.status == "CLEAR"  # 30 mm left to the slab edge, 25 mm required

    updated = demo.set_rule(fab.STRUCT, fab.PIPE, 40)
    assert (updated.status, updated.revision, updated.violations) == ("UPDATED", 1, 0)
    assert not demo.is_current(before)

    # The command that was previewed under the old rule is refused as stale ...
    assert demo.commit(180, revision=before.revision, epoch=before.epoch).status == "STALE"
    # ... and previewed again it is blocked by geometry: 30 mm is less than 40 mm.
    after = demo.preview(180)
    assert (after.status, after.reason) == ("BLOCKED", "near limit")
    assert after.stop_mm == pytest.approx(169.995, abs=0.002)
    assert after.limit.required_mm == pytest.approx(40.0)
    assert demo.commit(180).status == "BLOCKED"
    assert demo.revision == 1 and same_poses(demo.poses(), start)
    assert sc.model.rules == fab.default_rules()  # the model the scenario was built from is untouched


def test_reset_restores_poses_rule_and_revision(demo):
    """Two scenes played back to back: nothing of the first may leak into the second."""
    demo.open("move")
    home = {i: p.copy() for i, p in demo.scenario.home.items()}
    old = demo.commit(50)
    demo.set_rule(fab.STRUCT, fab.PIPE, 40)
    assert demo.preview(180).status == "BLOCKED"
    epoch = demo.epoch

    demo.reset()
    assert demo.epoch == epoch + 1 and demo.revision == 0
    assert demo.committed_offset_mm() == 0.0 and same_poses(demo.poses(), home)
    assert demo.preview(180).status == "CLEAR"  # the 25 mm rule is back
    assert not demo.is_current(old)  # a reply from before the reset must not be shown


# ----------------------------------------------------------------------------- the instrument
def test_foreign_pipe_is_kept_away_from_the_instrument(demo):
    sc = demo.open("instrument")
    pipe = sc.subject[0]
    assert sc.model.cls[ctl.INSTRUMENT] == fab.PRECISION and sc.model.clearance[ctl.INSTRUMENT] == 1.0
    assert demo.check_plant().rows == []

    # The instrument's own line is a declared contact; the foreign pipe is not.
    named = sc.model.intended_contacts()
    assert (ctl.INSTRUMENT, 13679) in named and (ctl.INSTRUMENT, pipe) not in named

    # A plain scene (class rules only) accepts the pipe 300 mm from the instrument.
    plain = sc.model.build()
    plain.check_all()
    plain.move(np.array([pipe], dtype=np.uint32), demo.targets(900)[pipe][None])
    plain.check_all()
    assert fc.clash_table(plain) == []

    # The protected scene reports exactly that pair, 300 mm against 1000 mm.
    rows = demo.end_pose_only(900)
    assert [(r["a"], r["b"], r["status"]) for r in rows] == [(ctl.INSTRUMENT, pipe, "clearance")]
    assert rows[0]["distance"] == pytest.approx(0.300) and rows[0]["required"] == 1.0

    # The editor stops the pipe after 200 mm, at 1 m from the instrument.
    r = demo.preview(900)
    assert (r.status, r.reason) == ("BLOCKED", "near limit")
    assert r.proven_mm == pytest.approx(199.995, abs=0.002)
    assert {r.limit.a, r.limit.b} == {ctl.INSTRUMENT, pipe}
    assert demo.commit(900).status == "BLOCKED" and demo.revision == 0
    assert demo.committed_offset_mm() == 0.0


def test_an_id_means_different_objects_in_different_scenarios(demo):
    pipe = demo.open("instrument").subject[0]
    assert demo.scenario.model.tag[pipe] == "guest_pipe"
    assert demo.open("injected").model.tag[pipe] != "guest_pipe"  # same id, another object


# ----------------------------------------------------------------------------- no proof
def test_uncertified_path_is_sent_to_review(demo):
    demo.open("review")
    start = demo.poses()
    r = demo.preview(200)
    assert (r.status, r.reason) == ("REVIEW", "no proof")
    assert r.proven_mm is None and r.stop_mm is None
    assert demo.commit(200).status == "REVIEW"
    assert demo.revision == 0 and same_poses(demo.poses(), start)


def test_describe_keeps_three_decimals(demo):
    demo.open("move")
    line = ctl.describe(demo.preview(1000))
    assert "BLOCKED" in line and "required 25.000 mm" in line and "184.995 mm" in line


def test_cuda_filter_gives_the_same_violations(demo):
    demo.open("injected")
    c = demo.compare_cuda(rounds=2)
    if not c.available:
        pytest.skip(c.reason)
    assert c.violations == 12
    # Every candidate pair is either proven clear on the GPU or handed back to the CPU.
    assert c.proved_clear + c.sent_back == c.candidates == 23815


def test_sampled_return_is_not_a_proof(demo):
    demo.open("move")
    assert demo.commit(170).status == "ACCEPTED"
    demo.set_rule(fab.STRUCT, fab.PIPE, 40)
    for reply in (demo.preview(0), demo.commit(0)):
        assert reply.status == "REVIEW" and reply.revision == 2
        assert reply.proven_mm is None and reply.stop_mm is None
        assert "proven clear" not in ctl.describe(reply)


def test_reopen_invalidates_even_revision_zero(demo):
    demo.open("move")
    r = demo.preview(50)
    demo.reset()
    assert demo.commit(50, revision=r.revision, epoch=r.epoch).status == "STALE"
    assert demo.commit(50, revision=r.revision).status == "STALE"
    assert demo.revision == 0 and demo.committed_offset_mm() == 0


def test_changed_rule_can_create_current_violations(demo):
    demo.open("move")
    assert demo.end_pose_only(180) == []
    assert demo.commit(180).status == "ACCEPTED"
    assert demo.set_rule(fab.STRUCT, fab.PIPE, 40).violations == 14
    assert len(demo.check_plant().rows) == len(demo.end_pose_only(180)) == 14
    assert demo.preview(0).reason == "start violation"


@pytest.mark.parametrize("name", ["clean", "injected"])
def test_static_scenario_has_no_transaction(demo, name):
    demo.open(name)
    assert demo.commit(0).reason == demo.preview(0).reason == "no subject"
    assert demo.revision == 0
    assert demo.end_pose_only(0) == demo.check_plant().rows


@pytest.mark.parametrize("size", ["S", "M"])
def test_unsupported_layout_rejected_before_loading(size):
    with pytest.raises(ValueError, match="L"):
        ctl.Demo(size)


def test_cuda_build_without_a_device(demo, monkeypatch):
    def unavailable():
        raise RuntimeError("CUDA: no device")
    demo.open("clean")
    monkeypatch.setattr(fc, "has_cuda", True)
    monkeypatch.setattr(fc, "Gpu", unavailable, raising=False)
    result = demo.compare_cuda()
    assert not result.available and "no device" in result.reason
    assert not demo.check_plant().rows


def test_reference_recovers_committed_pose_and_rule(demo):
    class BrokenMirror:
        def move(self, *args):
            raise RuntimeError("simulated mirror failure")
        def set_rule(self, *args):
            raise RuntimeError("simulated mirror failure")

    sc = demo.open("move")
    sc.reference = BrokenMirror()
    assert demo.commit(50).status == "ACCEPTED"
    for i in sc.subject:
        np.testing.assert_allclose(sc.reference.transform(i), demo.pose(i), rtol=0, atol=1e-12)
    sc.reference = BrokenMirror()
    assert demo.set_rule(fab.STRUCT, fab.PIPE, 40).status == "UPDATED"
    assert demo.revision == 2 and len(demo.end_pose_only(180)) == 14
    assert demo.check_plant().rows == []


def test_empty_lists_cannot_mask_different_poses(demo):
    sc = demo.open("move")
    sc.reference = sc.reference.fork()
    goal = demo.targets(50)
    sc.reference.move(np.array(list(goal), dtype=np.uint32), np.stack(list(goal.values())))
    assert not fc.clash_table(sc.reference) and not fc.clash_table(sc.editor)
    with pytest.raises(RuntimeError, match="disagree"):
        demo.check_plant()


def test_cuda_unknown_counts_as_cpu_work_and_mismatch_is_fatal(demo, monkeypatch):
    sc = demo.open("review")
    monkeypatch.setattr(fc, "has_cuda", True)
    monkeypatch.setattr(fc, "Gpu", object, raising=False)

    class Compare:
        disagree = False
        def check_all(self):
            self.gpu = False
        def check_all_gpu(self, card):
            self.gpu = True
            return dict(candidates=6, filter_clear=1, filter_near=2, filter_unknown=3)

    sc.reference = Compare()
    monkeypatch.setattr(fc, "clash_table", lambda s: [dict(a=0, b=1, status="hard")] if s.disagree and s.gpu else [])
    assert demo.compare_cuda(rounds=1).sent_back == 5
    sc.reference.disagree = True
    with pytest.raises(RuntimeError, match="changed the result"):
        demo.compare_cuda(rounds=1)
