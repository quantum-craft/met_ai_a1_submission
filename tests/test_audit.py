"""Policy exclusions and numerical edge cases for the physical-volume audit."""
from fractions import Fraction
from itertools import combinations, product
import json

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes as sh
from fabclash.audit import _world_bounds, volume_candidates


def test_audit_ignores_class_group_and_named_exemptions(monkeypatch):
    s = fc.Scene()
    unit = s.add_mesh(fc.Mesh(*sh.box()))
    s.set_rule(fab.STRUCT, fab.STRUCT, 0., fc.Policy.IGNORE)
    s.set_rule(fab.STRUCT, fab.TOOL, 0., fc.Policy.ALLOW_CONTACT)
    for k, (a, b, group) in enumerate([(fab.STRUCT, fab.STRUCT, 0), (fab.STRUCT, fab.TOOL, 0),
                                      (fab.POWER, fab.STRUCT, 12), (fab.TOOL, fab.TOOL, 0)]):
        s.add_instance(unit, sh.xform((3 * k, 0., 0.)), a, group=group)
        s.add_instance(unit, sh.xform((3 * k + .9998, 0., 0.)), b, group=group)
    s.set_pair_policy(6, 7, fc.Policy.IGNORE)
    sn = fc.measurement_snapshot(s)
    assert fc.scan_plant(sn)["rows"] == []
    for name in ("candidates", "role_candidates", "check_all", "check_roles", "rule_for"):
        monkeypatch.setattr(fc.Scene, name, lambda *_: pytest.fail("unexpected policy query"))
    all_pairs = volume_candidates(sn)
    assert all_pairs["pairs"] == [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert all_pairs["complete"] and all_pairs["possible_pairs"] == 28
    roles = volume_candidates(sn, scope="equipment_structure")
    assert roles["pairs"] == [(2, 3), (4, 5)] and roles["possible_pairs"] == 16
    narrow = volume_candidates(sn, scope="equipment_structure", equipment_classes=[fab.POWER])
    assert narrow["pairs"] == [(4, 5)] and narrow["possible_pairs"] == 4


def test_crossing_rods_hidden_by_depth_rule():
    # The intersection is a (24 um)^3 cube. A permissive rule can hide this
    # even with eps_depth reduced to 10 um.
    s = fc.Scene()
    for size, p in [((1000, 24, 24), (0, 0, 0)), ((24, 1000, 24), (150, 200, 0))]:
        mesh = s.add_mesh(fc.Mesh(*sh.box(np.array(size) * 1e-6)))
        s.add_instance(mesh, sh.xform(np.array(p) * 1e-6))
    s.set_rule(0, 0, 0., fc.Policy.ALLOW_CONTACT)
    sn = fc.measurement_snapshot(s, options=fc.Options(eps_depth=1e-5))
    assert not fc.scan_plant(sn)["rows"]
    assert volume_candidates(sn)["pairs"] == [(0, 1)]


@pytest.mark.parametrize("shift", [0., 2.**26, -2.**26])
def test_no_rounding_away_shallow_overlap(shift):
    # At large offsets, the translations of the boxes are exact but the
    # common face coordinate rounds to the same value in both objects.
    s = fc.Scene()
    for k, (delta_a, delta_b) in enumerate(((0., 0.), (2.**-32, 0.), (0., -2.**-32))):
        for j, d in enumerate((delta_a, delta_b)):
            mesh = s.add_mesh(fc.Mesh(*sh.box(center=(d, 0., 0.))))
            s.add_instance(mesh, sh.xform((shift + j, k * 2., 0.)))
    out = volume_candidates(fc.measurement_snapshot(s))
    assert out["pairs"] == [(2, 3), (4, 5)]  # touching alone has zero volume


def test_world_bounds_enclose_exact_transformed_corners():
    s = fc.Scene()
    mesh = s.add_mesh(fc.Mesh(*sh.box((1.3, 2.5, .7), center=(1e7, -.7, .21))))
    for rot in [(0., 0., 0.), (1e-15, 0., 1e-14), (.01, .23, -.41)]:
        s.add_instance(mesh, sh.xform((-1e7, .29, 100.), rot))
    lo, hi = _world_bounds(s, [0, 1, 2])
    for i in range(3):
        transform = s.transform(i)
        v, _ = s.mesh(mesh).geometry()
        for corner in product(*zip(v.min(axis=0), v.max(axis=0))):
            for k in range(3):
                dot = sum(Fraction(float(r)) * Fraction(float(x))
                          for r, x in zip(transform[k], (*corner, 1.)))
                assert Fraction(float(lo[i, k])) <= dot <= Fraction(float(hi[i, k]))


def test_random_against_brute_force_with_tombstones():
    rng = np.random.default_rng(901)
    s = fc.Scene()
    mesh = s.add_mesh(fc.Mesh(*sh.box()))
    lower, upper = {}, {}
    for i in range(80):
        pose = sh.xform(rng.uniform(-1., 1., 3), rng.uniform(-2., 2., 3))
        s.add_instance(mesh, pose, int(rng.choice([fab.STRUCT, fab.TOOL, fab.ACCESS])))
        xyz = sh.apply(s.transform(i), s.mesh(mesh).geometry()[0])
        lower[i], upper[i] = xyz.min(axis=0), xyz.max(axis=0)
    for i in (3, 17, 34, 69):
        s.remove_instance(i)
    sn = fc.measurement_snapshot(s)
    ids = [i for i in range(s.num_instances) if s.alive(i)]
    ref = [(a, b) for a, b in combinations(ids, 2)
           if np.all(upper[a] > lower[b]) and np.all(upper[b] > lower[a])]
    assert volume_candidates(sn)["pairs"] == ref
    assert volume_candidates(sn, scope="equipment_structure")["pairs"] == [
        (a, b) for a, b in ref if {s.class_of(a), s.class_of(b)} == {fab.STRUCT, fab.TOOL}]


def test_limits_are_explicit_and_do_not_change_total():
    s = fc.Scene()
    mesh = s.add_mesh(fc.Mesh(*sh.box()))
    empty = volume_candidates(fc.measurement_snapshot(s), max_pairs=0)
    assert empty["pairs"] == [] and empty["complete"] and empty["pair_count"] == 0
    for _ in range(20):
        s.add_instance(mesh, np.eye(4))
    sn = fc.measurement_snapshot(s)
    for limit in (0, 5, 190, 250):
        audit = volume_candidates(sn, max_pairs=limit)
        json.dumps(audit, allow_nan=False)
        assert audit["pair_count"] == 190
        assert len(set(audit["pairs"])) == min(limit, 190)
        assert audit["omitted_count"] == max(0, 190 - limit)
        assert audit["complete"] == (limit >= 190)
        assert audit["reason"] == (None if limit >= 190 else "pair_limit")
    for bad in (-1, True, 0.1):
        with pytest.raises((ValueError, TypeError)):
            volume_candidates(sn, max_pairs=bad)
    with pytest.raises(ValueError):
        volume_candidates(sn, scope="unrecognised")
