"""Nearest results are measured on the snapshot and include safe pairs."""
from pathlib import Path
import sys

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes as sh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import inspection  # noqa: E402
from nearest import Nearest  # noqa: E402


def run(sn, a, b, **opts):
    job = Nearest(sn, a, b, **opts)
    for _ in job:
        pass
    assert job.finished
    return job


def boxes(*positions):
    scene = fc.Scene()
    mid = scene.add_mesh(fc.Mesh(*sh.box()))
    for i, x in enumerate(positions):
        scene.add_instance(mid, sh.xform((x, 0., 0.)), int(i > 0))
    scene.set_rule(0, 1, .025)
    return scene


def test_values_are_per_a_ties_survive_pruning_and_self_is_excluded():
    sn = fc.measurement_snapshot(boxes(0., 2., -2., 2. + 8e-10, 2. + 3e-9, 40., 80.))
    result = run(sn, [0, 0, 5], [0, 1, 1, 2, 3, 4, 5, 6])
    assert result.total == result.done == 2
    assert result.status == "COMPLETE" and result.missing == 0
    assert [(r["a"], r["b"], r["rank"]) for r in result.rows] == [
        (0, 1, 1), (0, 2, 1), (0, 3, 1), (5, 4, 1)]
    assert result.queries < 2 * (7 - 1)
    assert all(r["verdict"] == "CLEAR" for r in result.rows)
    # Changing the limit does not turn a nearby but distinct distance into a tie.
    k = run(sn, [0], [1, 2, 3, 4, 5], k=4)
    assert [(r["b"], r["rank"]) for r in k.rows] == [(1, 1), (2, 1), (3, 1), (4, 4)]


def test_empty_no_candidate_boundary_and_clear_are_distinct():
    sn = fc.measurement_snapshot(boxes(0., 2., 20.))
    for aa, bb in (([], [0]), ([1], [])):
        job = run(sn, aa, bb)
        assert job.status == "EMPTY" and not job.complete and not job.rows
    assert run(sn, [0], [0]).status == "NO_CANDIDATES"
    far = run(sn, [0], [1, 2], k=None, radius_m=.8)
    assert far.queries == 0 and not far.rows and far.status == "NO_CANDIDATES"
    assert run(sn, [0], [1], radius_m=1. - 1e-10).status == "NO_CANDIDATES"
    edge = run(sn, [0], [1, 2], k=None, radius_m=1.)
    row, = edge.rows
    assert not edge.complete and edge.status == "REVIEW" and row["radius_boundary"]
    assert row["candidate"] == "review" and row["rank"] is None
    assert row["complete"] and row["verdict"] == "CLEAR"  # policy unchanged
    assert inspection.selected(sn, row)[1]["verdict"] == "CLEAR"
    inside = run(sn, [0, 2], [1], radius_m=1. + 1e-10)
    assert inside.complete and inside.missing == 1 and inside.rows[0]["distance_m"] == 1.


def test_margin_uses_policy_per_pair_and_separates_exempt_neighbours():
    s = fc.Scene()
    mid = s.add_mesh(fc.Mesh(*sh.box()))
    for x, role, group, tol in ((0., 0, 1, 0.), (1.01, 1, 1, 0.), (1.03, 1, 0, 0.),
                                (1.07, 2, 0, .04), (1.04, 2, 0, 0.)):
        s.add_instance(mid, sh.xform((x, 0., 0.)), role, group=group, tolerance=tol)
    s.set_rule(0, 1, .025)
    s.set_rule(0, 2, .050)
    s.set_pair_policy(0, 4, fc.Policy.ALLOW_CONTACT)
    sn = fc.measurement_snapshot(s)
    first, = run(sn, [0], range(5)).rows
    assert first["b"] == 1 and first["policy"] == "NOT_APPLICABLE"
    assert run(sn, [0], [2, 3, 4]).rows[0]["b"] == 2
    worst, exempt = run(sn, [0], range(5), order="margin").rows
    assert worst["b"] == 3 and worst["margin_m"] == pytest.approx(-.02)
    assert worst["required_m"] == pytest.approx(.09) and worst["verdict"] == "BLOCKED"
    assert exempt["b"] == 1 and exempt["distance_m"] == pytest.approx(.01)
    assert exempt["candidate"] == "no_rule" and exempt["rank"] is None
    assert run(sn, [0], [1], order="margin").status == "NO_CANDIDATES"
    # Radius constrains geometry before sorting by margin.
    best, = run(sn, [0], [2, 3, 4], order="margin", radius_m=.06).rows
    assert best["b"] == 2 and best["margin_m"] == pytest.approx(.005)


@pytest.mark.parametrize("order", ["distance", "margin"])
def test_multicomponent_containment_beats_apparently_shorter_gap(order):
    scene = fc.Scene()
    for i, geom in enumerate((sh.box((6., 6., 6.)), sh.box(center=(3.52, 0., 0.)),
                              sh.merge([sh.box(), sh.box(center=(1.5, 0., 0.))]))):
        scene.add_instance(scene.add_mesh(fc.Mesh(*geom)), sh.xform(), i)
    scene.set_rule(0, 1, 1.)  # negative margin, still secondary to real overlap
    sn = fc.measurement_snapshot(scene, assembly_meshes=[2])
    for pair in (run(sn, [0], [1, 2], order=order), run(sn, [2], [0], order=order, radius_m=0.)):
        row, = pair.rows
        assert pair.complete and row["geometry"] == "contained"
        assert row["surface_gap_m"] > .02 and row["distance_m"] == 0.
        assert row["margin_m"] is None and row["rank"] == 1 and len(row["regions"]) == 2
        assert inspection.selected(sn, row)[1]["overlap_m3"] == pytest.approx(2.)


def test_unknown_nearer_solid_does_not_become_a_clear_answer():
    s = boxes(0., 1.1, 50.)
    v, t = sh.box()
    bad = s.add_mesh(fc.Mesh(v, t[:-1]))
    s.add_instance(bad, sh.xform((1.03, 0., 0.)))
    s.add_instance(bad, sh.xform((600., 0., 0.)))
    sn = fc.measurement_snapshot(s, strict=False)
    job = run(sn, [0], [1, 2, 3, 4])
    assert job.status == "REVIEW" and job.pending == 1 and not job.complete
    review, known = job.rows
    assert review["b"] == 3 and review["candidate"] == "review"
    assert review["distance_m"] is review["rank"] is None
    assert known["b"] == 1 and known["verdict"] == "CLEAR"
    assert run(sn, [0], [1, 4]).complete  # remote defects cannot affect the ranking


def test_distance_uses_triangles_inside_a_hole_and_keeps_the_contact_policy():
    s = boxes(0., 1.08, 1.)
    plate = sh.plate_with_holes(-2, 2, -2, 2, -.5, .5, [(-.75, .75, -.75, .75)])
    s.add_instance(s.add_mesh(fc.Mesh(*plate)), sh.xform(), 1)
    s.set_pair_policy(0, 2, fc.Policy.ALLOW_CONTACT)
    sn = fc.measurement_snapshot(s)
    # The plate has the same centre and an overlapping box, yet its actual
    # face is farther away than a separate box that begins 80 mm away.
    nearest, = run(sn, [0], [1, 3], max_rows=1).rows
    assert nearest["b"] == 1 and nearest["distance_m"] == pytest.approx(.08)
    contact, = run(sn, [0], [1, 2, 3]).rows
    assert contact["b"] == 2 and contact["distance_m"] == 0.
    assert contact["policy"] == "ALLOW_CONTACT" and contact["verdict"] == "CLEAR"


@pytest.mark.parametrize("options", [dict(k=1), dict(k=None, radius_m=3.)])
def test_output_budget_aborts_all_groups_instead_of_truncating_ties(options):
    sn = fc.measurement_snapshot(boxes(10., 0., 12., 2., -2.))
    job = Nearest(sn, [0, 1], [2, 3, 4], max_rows=2, **options)
    while not job.done:
        next(job)
    assert len(job.rows) == 1 and not job.complete
    with pytest.raises(ValueError, match="More than 2 results"):
        list(job)
    assert job.status == "LIMIT" and job.finished and not job.complete
    assert job.done == 0 and job.rows == [] and list(job) == []
    exact = run(sn, [0, 1], [2, 3, 4], max_rows=3, **options)
    assert exact.complete and len(exact.rows) == 3


def test_incremental_query_is_bound_to_snapshot_and_stale_results_cannot_be_reused():
    editor = fc.Editor(boxes(0., 1.026, 2., 3.))
    sn = fc.measurement_snapshot(editor)
    job = Nearest(sn, [0], range(4), k=2)
    assert job.status == "RUNNING" and job.snapshot is sn
    while not job.queries:
        next(job)
    assert job.queries == 1 and job.done == 0 and not job.rows
    editor.set_rule(0, 0, 1, .04)
    assert not job.snapshot.is_current(editor)
    for _ in job:
        pass
    assert job.queries == 2 and job.rows[0]["verdict"] == "CLEAR"
    fresh = fc.measurement_snapshot(editor)
    assert run(fresh, [0], [1]).rows[0]["verdict"] == "BLOCKED"
    with pytest.raises(ValueError, match="snapshot"):
        inspection.selected(fresh, job.rows[0])


@pytest.mark.parametrize("order", ["distance", "margin"])
def test_against_exhaustive_on_renamed_rotated_permuted_cross_floor_models(order):
    rng = np.random.default_rng(157)
    points = rng.uniform(-.4, .4, (27, 3))
    points[:, 0] += 2. * np.arange(len(points))
    for sequence in (np.arange(len(points)), rng.permutation(len(points))):
        m = fab.FabModel()
        m.rules = []
        m.add_mesh("unrelated asset", sh.box((.9, .6, .3)))
        aa, bb = [], []
        for j in sequence:
            pose = sh.xform(points[j], rng.normal(size=3))
            i = m.place("unrelated asset", pose, int(j % 2), clearance=float(j % 3) * .55,
                        tag=f"Arbitrary-{j}", floor=12 if j % 2 else 91)
            (aa if j % 2 else bb).append(i)
        sn = fc.measurement_snapshot(m.build(), model=m)
        for left, right in ((aa, bb), (bb, aa)):
            query = run(sn, left, right, order=order, k=3)
            assert query.complete and query.queries < len(left) * len(right) / 2
            for i in left:
                got = [r for r in query.rows if r["a"] == i]
                all_pairs = [fc.measure_interference(sn, i, j) for j in right]
                key = "surface_gap_m" if order == "distance" else "margin_m"
                expected = sorted(all_pairs, key=lambda r: r[key])[:3]
                assert [r["b"] for r in got] == [r["b"] for r in expected]
                assert all(r["floor_a"] != r["floor_b"] for r in got)


def test_reject_invalid_input_instead_of_clearing_a_query():
    sn = fc.measurement_snapshot(boxes(0., 1.5))
    for opts in (dict(k=None), dict(k=0), dict(k=True), dict(order="centre"),
                 dict(radius_m=-1.), dict(radius_m=np.inf), dict(tol_m=0.),
                 dict(max_rows=0), dict(max_rows=False)):
        with pytest.raises(ValueError):
            Nearest(sn, [0], [1], **opts)
    for invalid in (True, -1, 2, .2):
        with pytest.raises((ValueError, TypeError)):
            Nearest(sn, [invalid], [1])


@pytest.mark.parametrize("permutation", [(0, 1, 2, 3, 4), (3, 1, 0, 4, 2)])
def test_sources_without_rank_are_identified_by_snapshot_id_and_reason(permutation):
    # One receiver. The other four objects are inside, outside, exempt, and
    # exactly at the radius boundary. No names or contiguous source IDs needed.
    s = fc.Scene()
    mid = s.add_mesh(fc.Mesh(*sh.box()))
    ids = {}
    for slot in permutation:
        ids[slot] = s.add_instance(mid, sh.xform(((0., 1.25, 20., -1.25, 2.)[slot], 0., 0.)),
                                   int(slot != 0), group=5 if slot in (0, 3) else 0)
    s.set_rule(0, 1, .025)
    sn = fc.measurement_snapshot(s)
    sources = [ids[k] for k in (4, 3, 2, 1, 2)]
    target = [ids[0]]
    job = run(sn, sources, target, k=None, radius_m=1., order="margin")
    assert job.status == "REVIEW" and job.missing == 3 and job.done == 4
    assert job.unranked == {ids[2]: "outside_radius", ids[3]: "no_rule", ids[4]: "review"}
    assert list(job.unranked) == sorted(job.unranked)
    assert {r["a"]: r["candidate"] for r in job.rows} == {
        ids[1]: "ranked", ids[3]: "no_rule", ids[4]: "review"}
    # Without a rule, a valid distance still ranks in distance mode.
    distance = run(sn, sources, target, k=None, radius_m=1.)
    assert distance.unranked == {ids[2]: "outside_radius", ids[4]: "review"}
    assert run(sn, target, target, radius_m=1.).unranked == {ids[0]: "self_only"}
    assert run(sn, [ids[3]], target, order="margin").unranked == {ids[3]: "no_rule"}
    assert run(sn, [], target).unranked == {}


def test_unranked_sources_do_not_survive_an_aborted_search():
    sn = fc.measurement_snapshot(boxes(100., 0., 1.25, -1.25))
    job = Nearest(sn, [0, 1], [2, 3], k=None, radius_m=1., max_rows=1)
    while not job.done:
        next(job)
    assert job.unranked == {0: "outside_radius"}
    with pytest.raises(ValueError, match="More than"):
        list(job)
    assert job.status == "LIMIT" and not job.unranked and not job.missing
