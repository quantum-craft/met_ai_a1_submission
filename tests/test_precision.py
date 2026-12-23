"""Precision is a measurement with a policy and evidence, not a clash lookup."""
import json
import math

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, oracle, shapes as sh


def column(gap=0.025, *, tol=(0., 0.), world=None, subdiv=1, thickness=1.):
    s = fc.Scene()
    for rule in fab.default_rules():
        s.set_rule(*rule)
    world = np.eye(4) if world is None else world
    m = s.add_mesh(fc.Mesh(*sh.box((thickness, 1., 3.), subdiv=subdiv)))
    n = s.add_mesh(fc.Mesh(*sh.box(subdiv=subdiv)))
    s.add_instance(m, world, fab.STRUCT, tolerance=tol[0])
    s.add_instance(n, world @ sh.xform(((1. + thickness) / 2 + gap, 0, 0)),
                   fab.PRECISION, 0.025, tolerance=tol[1])
    return s


@pytest.mark.parametrize("um,verdict", [(24999, "BLOCKED"), (25000, "CLEAR"), (25001, "CLEAR")])
def test_precise_including_passing_pairs(monkeypatch, um, verdict):
    s = column(um * 1e-6)
    assert s.rule_for(0, 1)[0] == 0.0   # low-level class policy
    ed = fc.Editor(s)
    snap = fc.measurement_snapshot(ed)
    def forbidden(*args, **kwargs):
        pytest.fail("a measured pair cannot trigger a new sweep, edit, copy or plant check")
    for name in ("check_all", "move", "sweep", "fork", "candidates"):
        monkeypatch.setattr(fc.Scene, name, forbidden)
    for a, b in [(0, 1), (1, 0)]:
        r = fc.measure_clearance(snap, a, b, abs_tol_m=1e-9)
        assert r["complete"] and r["verdict"] == verdict
        assert r["policy"] == "CHECK" and r["required_m"] == .025
        assert r["lower_m"] <= um * 1e-6 <= r["upper_m"]
        assert r["upper_m"] - r["lower_m"] <= r["abs_tol_m"]
        assert r["margin_m"] == pytest.approx((um-25000)*1e-6, abs=1e-13)
        assert r["at_design_boundary"] is (um == 25000)
        assert r["shortfall_m"] == pytest.approx(max(0., (25000-um)*1e-6), abs=1e-13)
        assert math.dist(r["pa_m"], r["pb_m"]) == pytest.approx(um*1e-6, abs=1e-13)
        assert all(0 <= r[k] < 12 for k in ("ta", "tb"))
        assert r["visits"] > 0 and r["tri_tests"] > 0
        json.dumps(r, allow_nan=False)


def test_both_model_tolerances_count_once_and_threshold_is_not_design_requirement():
    for delta, verdict in [(-1e-6, "BLOCKED"), (-1e-9, "REVIEW"), (0., "CLEAR"), (1e-6, "CLEAR")]:
        s = column(.025003 + delta, tol=(2e-6, 1e-6), thickness=.0001)
        r = fc.measure_clearance(fc.measurement_snapshot(s), 0, 1)
        assert r["design_m"] == pytest.approx(.025)
        assert r["required_m"] == pytest.approx(.025003)
        assert r["threshold_m"] == pytest.approx(.025003-1e-9, abs=1e-15)
        assert r["verdict"] == verdict
        if verdict == "REVIEW":
            assert r["reason"] == "policy_boundary"
    assert fc.measure_clearance(fc.measurement_snapshot(column(1e-6)), 0, 1)["verdict"] != "CLEAR"


def test_rotation_and_metre_scale_precision_limit():
    world = sh.xform((100., -35., 7.), (.2, .3, .7))
    r = fc.measure_clearance(fc.measurement_snapshot(column(world=world)), 0, 1)
    assert r["lower_m"] <= .025 <= r["upper_m"] and r["complete"]
    assert math.dist(r["pa_m"], r["pb_m"]) == pytest.approx(.025, abs=1e-13)
    far = column(world=sh.xform((1e7, 0., 0.)))
    snap = fc.measurement_snapshot(far)
    r = fc.measure_clearance(snap, 0, 1)
    assert r["verdict"] == "REVIEW" and r["upper_m"] - r["lower_m"] > 1e-9
    assert r["reason"] == "width_exceeds_tolerance"


def test_witness_gap_not_distance_field_for_ill_conditioned_edges():
    # A fixed draw from the long parallel-edge family in test_primitives.
    a = np.array([[-21.770453339860307, 9.851660691141008, 7.3479346080100765],
                  [21.770453339860307, -9.851660691141008, -7.3479346080100765],
                  [-0.20363829221106486, -0.34398655412010903, -0.142143225409916]])
    b = np.array([[-3.2467293561728456, 1.4692951661151301, 1.0959894441359606],
                  [40.29417732359443, -18.234026216011603, -13.599879771954134],
                  [18.727362275921855, -8.038378970828127, -6.109801938499171]])
    ref = math.sqrt(float(oracle.exact_tri_tri_dist2(a, b)))
    s = fc.Scene()
    for t in (a, b):
        s.add_instance(s.add_mesh(fc.Mesh(t, np.array([[0, 1, 2]], dtype=np.uint32))), np.eye(4))
    s.set_rule(0, 0, .001)
    opts = fc.Options(eps_touch=156.114e-6)
    snap = fc.measurement_snapshot(s, surface_ids=[0, 1], options=opts)
    r = fc.measure_clearance(snap, 0, 1)
    assert r["exact"] and r["verdict"] == "REVIEW" and not r["complete"]
    assert r["lower_m"] < opts.eps_touch < ref <= r["upper_m"]
    assert r["upper_m"] - r["lower_m"] > 3e-9 and r["retries"] == 0
    assert fc.measure_clearance(snap, 0, 1, abs_tol_m=1e-8)["reason"] == "touch_boundary"


def test_unresolved_budget_or_invalid_point_never_fabricates_distance(monkeypatch):
    snap = fc.measurement_snapshot(column(subdiv=4))
    r = fc.measure_clearance(snap, 0, 1, max_visits=1)
    assert r["verdict"] == "REVIEW" and r["reason"] == "visit_budget"
    assert r["surface_gap_m"] is None and r["retries"] == 0 and r["pa_m"] is None
    json.dumps(r, allow_nan=False)
    q = snap._scene.measure_pair(0, 1)
    for change in ({"surface_error_m": 1.}, {"ta": -1}, {"lower": .5}, {"witness_m": math.inf},
                   {"pa": [1e5, 1e5, 1e5]}):
        monkeypatch.setattr(fc.Scene, "measure_pair", lambda *_: {**q, **change})
        r = fc.measure_clearance(snap, 0, 1)
        assert not r["complete"] and r["verdict"] == "REVIEW" and r["pa_m"] is None
        json.dumps(r, allow_nan=False)


def test_reuse_snapshot_after_new_revision_or_new_session():
    ed = fc.Editor(column(.026))
    sn = fc.measurement_snapshot(ed)
    assert sn.is_current(ed) and not sn.is_current(fc.Editor(column(.026)))
    assert ed.set_rule(0, fab.STRUCT, fab.PRECISION, .035)["status"] == "UPDATED"
    assert not sn.is_current(ed)
    assert fc.measure_clearance(sn, 0, 1)["verdict"] == "CLEAR"
    r = fc.measure_clearance(fc.measurement_snapshot(ed), 0, 1)
    assert r["revision"] == 1 and r["verdict"] == "BLOCKED"


def test_contract_exclusions_and_inputs():
    s = column()
    s.set_pair_policy(0, 1, fc.Policy.IGNORE)
    snap = fc.measurement_snapshot(s)
    r = fc.measure_clearance(snap, 0, 1)
    assert r["verdict"] == "NOT_APPLICABLE" and r["required_m"] is None
    assert r["margin_m"] is None and r["surface_gap_m"] == pytest.approx(.025)
    for bad in (True, -1, .5, 1, 2):
        with pytest.raises((TypeError, ValueError)):
            fc.measure_clearance(snap, bad, 1)
    for bad in (0, -1, np.inf, np.nan, True):
        with pytest.raises((TypeError, ValueError)):
            fc.measure_clearance(snap, 0, 1, abs_tol_m=bad)
    with pytest.raises(ValueError):
        fc.measurement_snapshot(s, unit="mm")
    s.remove_instance(1)
    with pytest.raises(ValueError):
        fc.measure_clearance(fc.measurement_snapshot(s), 0, 1)


def test_clearance_and_overlap_occupy_different_fields():
    for d, geom in [(0, "contact"), (-.0002, "contact"), (-.01, "hard")]:
        sn = fc.measurement_snapshot(column(d))
        r = fc.measure_clearance(sn, 0, 1)
        assert r["geometry"] == geom and r["verdict"] == "BLOCKED"
        assert r["overlap_m3"] is None and r["shortfall_m"] is None and not r["complete"]
    s = column(-.01)
    s.set_pair_policy(0, 1, fc.Policy.ALLOW_CONTACT)
    assert fc.measure_clearance(fc.measurement_snapshot(s), 0, 1)["verdict"] == "BLOCKED"
