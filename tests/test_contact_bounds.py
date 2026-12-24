"""Distinguish an unresolved volume, a policy decision, and a surface witness."""
import math

import pytest

import fabclash as fc
from fabclash import shapes


def _pair(policy, bodies):
    scene = fc.Scene()
    for i, (dims, position) in enumerate(bodies):
        asset = scene.add_mesh(fc.Mesh(*shapes.box(dims)))
        scene.add_instance(asset, shapes.xform(position), i)
    scene.set_rule(0, 1, 0., policy)
    return fc.measurement_snapshot(scene)


@pytest.mark.parametrize("policy, expected", [(fc.Policy.CHECK, "BLOCKED"),
                                               (fc.Policy.ALLOW_CONTACT, "CLEAR")])
@pytest.mark.parametrize("axis", range(3))
def test_contact_at_noninteger_height_in_both_query_orders(policy, expected, axis):
    # The represented planes are just apart, but outward-rounded bounds overlap.
    def rotate(xyz):
        return xyz[axis:] + xyz[:axis]

    for z in (0., 12.1):
        sn = _pair(policy, [(rotate((10., 10., .3)), rotate((0., 0., z-.15))),
                            (rotate((1., 1., 1.7)), rotate((.3, .2, z+.85)))])
        report = fc.plant_details(sn)
        assert report["complete"] and bool(report["rows"]) == (expected == "BLOCKED")
        for a, b in ((0, 1), (1, 0)):
            row = fc.measure_interference(sn, a, b, include_mesh=True)
            assert row["complete"] and row["verdict"] == expected
            assert row["geometry"] == "contact"
            if z:
                assert row["quality"] == "bounded_volume"
                assert row["overlap_m3"] is None and 0 < row["volume_upper_m3"] < 1e-12
                assert not row["regions"] and "intersection_mesh" not in row


@pytest.mark.parametrize("policy", [fc.Policy.CHECK, fc.Policy.ALLOW_CONTACT])
def test_real_thin_overlap_is_not_a_roundoff_contact(policy):
    def boxes(x):
        return _pair(policy, [((1., 1., 1.), (0., 0., 0.)), ((1., 1., 1.), (x, 0., 0.))])

    x = math.nextafter(1., 0.)
    sn = boxes(x)
    for row in (fc.measure_interference(sn, 0, 1), fc.audit_volumes(sn)["rows"][0]):
        assert not row["complete"] and row["verdict"] == "REVIEW"
        assert row["overlap_m3"] is None and row["volume_upper_m3"] >= 1.-x
    measured = fc.measure_interference(boxes(1.-6e-6), 0, 1)
    assert measured["verdict"] == "BLOCKED"
    assert measured["overlap_m3"] == pytest.approx(6e-6, abs=1e-14)


def test_off_surface_points_keep_only_valid_bounds_after_both_attempts(monkeypatch):
    sn = _pair(fc.Policy.CHECK, [((1., 1., 1.), (0., 0., 0.)), ((1., 1., 1.), (1.25, 0., 0.))])
    native_query = fc.Scene.measure_pair

    def imprecise(*args):
        # Force residual failure in both local frames. A narrow interval
        # must not grant permission to publish invalid endpoints.
        return dict(native_query(*args), surface_error_m=1e-11)

    monkeypatch.setattr(fc.Scene, "measure_pair", imprecise)
    for query in (fc.measure_clearance, fc.measure_interference):
        row = query(sn, 0, 1)
        assert row["verdict"] == "REVIEW" and not row["complete"]
        assert row["reason"] == "off_surface_witness"
        assert row["lower_m"] <= .25 < .25 + 2e-11 <= row["upper_m"]
        assert row["upper_m"] - row["lower_m"] < row["abs_tol_m"]
        assert row["pa_m"] is row["pb_m"] is row["surface_gap_m"] is None
        assert row["point_kind"] == "unavailable"
    assert row["retries"] == 1
    monkeypatch.setattr(fc.Scene, "measure_pair", lambda *args: dict(imprecise(*args), pa=[999., 0., 0.]))
    bad = fc.measure_interference(sn, 0, 1)
    assert bad["lower_m"] is bad["upper_m"] is None and not bad["complete"]
