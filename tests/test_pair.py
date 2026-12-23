"""Mesh-pair distance query (BVH branch & bound) versus three independent references:
the O(n*m) brute force, the exact rational oracle, and the FCL library."""
import math

import numpy as np
import pytest

import fabclash as fc
from fabclash import oracle, shapes


def _shape(rng, kind=None, res=1.0):
    kind = kind or rng.choice(["box", "cyl", "torus", "sphere"])
    if kind == "box":
        return shapes.box(rng.uniform(0.3, 2.0, 3), subdiv=int(max(1, round(3 * res))))
    if kind == "cyl":
        return shapes.cylinder(rng.uniform(0.2, 1.0), rng.uniform(0.3, 2.5), seg=int(16 * res), stacks=int(max(1, 3 * res)))
    if kind == "torus":
        return shapes.torus(rng.uniform(0.6, 1.5), rng.uniform(0.1, 0.4), nu=int(24 * res), nv=int(12 * res))
    return shapes.sphere(rng.uniform(0.3, 1.2), nu=int(20 * res), nv=int(10 * res))


def _pose(rng, spread):
    M = shapes.random_rotation(rng)
    M[:3, 3] = rng.uniform(-spread, spread, 3)
    return M


def test_shapes_are_closed_and_outward():
    rng = np.random.default_rng(0)
    for kind in ["box", "cyl", "torus", "sphere"]:
        V, T = _shape(rng, kind)
        m = fc.Mesh(V, T)
        assert m.closed, kind
        assert shapes.signed_volume(V, T) > 0, kind
        assert m.num_tris == len(T)
    # an open mesh must be reported as not closed
    V, T = shapes.box((1, 1, 1))
    assert not fc.Mesh(V, T[:-2]).closed


def test_bvh_matches_brute_force():
    """Same triangle kernel, so the two answers must agree to the last few bits,
    for separated, touching and intersecting configurations alike."""
    rng = np.random.default_rng(11)
    n_contact = 0
    for it in range(300):
        A, B = _shape(rng), _shape(rng)
        ma, mb = fc.Mesh(*A, max_leaf=int(rng.choice([1, 2, 4, 8]))), fc.Mesh(*B, max_leaf=int(rng.choice([1, 2, 4, 8])))
        xa, xb = _pose(rng, 100.0), None
        xb = _pose(rng, 100.0)
        xb[:3, 3] = xa[:3, 3] + rng.uniform(-1, 1, 3) * rng.choice([0.5, 2.0, 5.0])
        ref = fc.pair_distance_brute(ma, xa, mb, xb)
        got = fc.pair_distance(ma, xa, mb, xb, stop=0.0)
        assert got["within"] and not got["incomplete"]
        assert abs(got["dist"] - ref["dist"]) <= 1e-12, (it, got["dist"], ref["dist"])
        assert abs(np.linalg.norm(got["pa"] - got["pb"]) - got["dist"]) <= 1e-9
        if ref["dist"] == 0.0:
            n_contact += 1
        else:
            assert got["exact"]
    assert n_contact > 20


def test_bvh_matches_exact_oracle_on_tiny_meshes():
    rng = np.random.default_rng(12)
    for it in range(25):
        A = shapes.box(rng.uniform(0.3, 1.5, 3))
        B = shapes.box(rng.uniform(0.3, 1.5, 3))
        xa, xb = _pose(rng, 5.0), _pose(rng, 5.0)
        xb[:3, 3] = xa[:3, 3] + rng.uniform(-2.5, 2.5, 3)
        got = fc.pair_distance(fc.Mesh(*A), xa, fc.Mesh(*B), xb)
        exact = oracle.brute_mesh_distance(A[0], A[1], xa, B[0], B[1], xb)
        assert abs(got["dist"] - exact) <= 1e-12, (it, got["dist"], exact)


def test_axis_aligned_boxes_closed_form():
    """Boxes with a known gap: distance is the closed-form box-box distance."""
    rng = np.random.default_rng(13)
    for _ in range(200):
        sa, sb = rng.uniform(0.2, 3.0, 3), rng.uniform(0.2, 3.0, 3)
        ca, cb = rng.uniform(-50, 50, 3), None
        cb = ca + rng.uniform(-4, 4, 3)
        gap = np.maximum(0.0, np.abs(cb - ca) - (sa + sb) / 2)
        expect = float(np.linalg.norm(gap))
        ma, mb = fc.Mesh(*shapes.box(sa, subdiv=3)), fc.Mesh(*shapes.box(sb, subdiv=2))
        got = fc.pair_distance(ma, shapes.xform(ca), mb, shapes.xform(cb))
        if expect > 0:
            assert abs(got["dist"] - expect) <= 1e-12
        else:
            # interiors overlap: surfaces intersect unless one box is strictly inside the other
            inside = np.all(np.abs(cb - ca) + sb / 2 < sa / 2) or np.all(np.abs(cb - ca) + sa / 2 < sb / 2)
            if not inside:
                assert got["dist"] <= 1e-12


def test_threshold_semantics():
    rng = np.random.default_rng(14)
    for _ in range(200):
        A, B = _shape(rng), _shape(rng)
        ma, mb = fc.Mesh(*A), fc.Mesh(*B)
        xa, xb = _pose(rng, 10.0), _pose(rng, 10.0)
        xb[:3, 3] = xa[:3, 3] + rng.uniform(-4, 4, 3)
        true = fc.pair_distance_brute(ma, xa, mb, xb)["dist"]
        # (1) clearance smaller than the true distance: must be certified as "not within"
        if true > 1e-6:
            d = true * rng.uniform(0.1, 0.999)
            r = fc.pair_distance(ma, xa, mb, xb, dmax=d, stop=0.0)
            assert not r["within"] and not r["incomplete"]
            assert d <= r["lower"] <= true + 1e-12, (d, r["lower"], true)
        # (2) clearance larger than the true distance: violation, exact minimum reported
        d = true * rng.uniform(1.001, 3.0) + 1e-3
        r = fc.pair_distance(ma, xa, mb, xb, dmax=d, stop=0.0)
        assert r["within"] and abs(r["dist"] - true) <= 1e-12
        # (3) any-hit mode (stop = dmax): violation flagged, reported distance is an upper bound <= d
        r = fc.pair_distance(ma, xa, mb, xb, dmax=d, stop=d)
        assert r["within"] and true - 1e-12 <= r["dist"] <= d


def test_symmetry_and_common_motion():
    rng = np.random.default_rng(15)
    for _ in range(100):
        A, B = _shape(rng), _shape(rng)
        ma, mb = fc.Mesh(*A), fc.Mesh(*B)
        xa, xb = _pose(rng, 10.0), _pose(rng, 10.0)
        xb[:3, 3] = xa[:3, 3] + rng.uniform(-4, 4, 3)
        d1 = fc.pair_distance(ma, xa, mb, xb)["dist"]
        d2 = fc.pair_distance(mb, xb, ma, xa)["dist"]
        assert abs(d1 - d2) <= 1e-11
        G = _pose(rng, 300.0)  # move the whole pair somewhere else in the plant
        d3 = fc.pair_distance(ma, G @ xa, mb, G @ xb)["dist"]
        assert abs(d1 - d3) <= 1e-9


def test_visit_budget_reports_incomplete():
    rng = np.random.default_rng(16)
    A, B = shapes.torus(1.0, 0.3, 96, 48), shapes.torus(1.0, 0.3, 96, 48)
    ma, mb = fc.Mesh(*A), fc.Mesh(*B)
    xa, xb = shapes.xform(), shapes.xform((0.0, 0.0, 0.61))  # nearly parallel surfaces, 1 cm apart
    full = fc.pair_distance(ma, xa, mb, xb)
    assert full["exact"] and abs(full["dist"] - 0.01) < 2e-3
    cut = fc.pair_distance(ma, xa, mb, xb, max_visits=5)
    assert cut["incomplete"] and not cut["exact"] and cut["lower"] == 0.0


def test_float32_kernel_within_band():
    rng = np.random.default_rng(17)
    worst = 0.0
    for _ in range(200):
        A, B = _shape(rng), _shape(rng)
        ma, mb = fc.Mesh(*A), fc.Mesh(*B)
        xa, xb = _pose(rng, 300.0), _pose(rng, 300.0)  # far from the origin on purpose
        xb[:3, 3] = xa[:3, 3] + rng.uniform(-4, 4, 3)
        d64 = fc.pair_distance(ma, xa, mb, xb)["dist"]
        d32 = fc.pair_distance_f32(ma, xa, mb, xb)["dist"]
        worst = max(worst, abs(d64 - d32))
    print(f"float32 pair query (objects ~300 m from origin, evaluated in local frame): max abs err {worst:.3e} m")
    assert worst < 1e-4


def test_against_fcl():
    """Independent library cross-check (FCL, OBBRSS BVH + its own triangle distance)."""
    fcl = pytest.importorskip("fcl")
    rng = np.random.default_rng(18)
    worst = 0.0
    n_sep = n_col = 0
    for it in range(150):
        A, B = _shape(rng, res=1.5), _shape(rng, res=1.5)
        xa, xb = _pose(rng, 20.0), _pose(rng, 20.0)
        xb[:3, 3] = xa[:3, 3] + rng.uniform(-1, 1, 3) * rng.choice([1.0, 3.0, 6.0])
        got = fc.pair_distance(fc.Mesh(*A), xa, fc.Mesh(*B), xb)

        objs = []
        for (V, T), X in ((A, xa), (B, xb)):
            m = fcl.BVHModel()
            m.beginModel(len(V), len(T))
            m.addSubModel(V, T.astype(np.int64))
            m.endModel()
            objs.append(fcl.CollisionObject(m, fcl.Transform(X[:3, :3], X[:3, 3])))
        cres = fcl.CollisionResult()
        fcl.collide(objs[0], objs[1], fcl.CollisionRequest(), cres)
        if cres.is_collision:
            n_col += 1
            assert got["dist"] <= 1e-9, (it, got["dist"])
        else:
            dres = fcl.DistanceResult()
            dref = fcl.distance(objs[0], objs[1], fcl.DistanceRequest(), dres)
            n_sep += 1
            assert got["dist"] > 0.0
            worst = max(worst, abs(got["dist"] - dref))
            assert abs(got["dist"] - dref) <= 1e-7 * max(1.0, dref), (it, got["dist"], dref)
    print(f"FCL cross-check: separated={n_sep} colliding={n_col} max |diff|={worst:.3e} m")
    assert n_sep > 30 and n_col > 30


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))


def test_tie_tolerance_prunes_parallel_faces_without_moving_a_verdict():
    """Two flat faces closer than required are the worst case of an exact search: every
    facing triangle pair ties for the minimum.  The tie tolerance must remove that cost,
    and must do it without changing a single answer to "closer than the limit?"."""
    V, T = shapes.box((3.0, 2.0, 2.5), subdiv=24)
    V = V + np.array([0.3, 0.1, 0.7])  # coordinates float32 cannot represent exactly
    M = fc.Mesh(V, T)
    XA = shapes.xform((5.1, 5.3, 1.25), (0, 0, 0.3))
    XB = XA @ shapes.xform((3.4, 0, 0))  # faces 0.4 apart
    plain = fc.pair_distance(M, XA, M, XB, dmax=0.6, stop=1e-6, certify=True)
    tied = fc.pair_distance(M, XA, M, XB, dmax=0.6, stop=1e-6, certify=True, tie=1e-9, decide=0.6)
    assert abs(plain["dist"] - 0.4) < 1e-12 and plain["exact"]
    assert 0 <= tied["dist"] - plain["dist"] <= 1e-9 and tied["exact"]
    assert tied["visits"] * 50 < plain["visits"], (tied["visits"], plain["visits"])
    print(f"\n  parallel faces, {len(T)} triangles each: {plain['visits']} node visits without the tolerance, {tied['visits']} with it")

    # Verdicts.  For random pairs and for limits set a hair above and below the true
    # distance, the tolerant search must answer exactly like the plain one.
    rng = np.random.default_rng(77)
    n = flips = 0
    for it in range(400):
        A, B = _shape(rng), _shape(rng)
        ma, mb = fc.Mesh(*A), fc.Mesh(*B)
        xa = _pose(rng, 50.0)
        xb = _pose(rng, 50.0)
        xb[:3, 3] = xa[:3, 3] + rng.uniform(-1, 1, 3) * rng.choice([1.5, 3.0])
        d = fc.pair_distance(ma, xa, mb, xb)["dist"]
        if d <= 1e-6:
            continue
        for need in (d * (1 - 1e-13), d * (1 + 1e-13), d - 5e-10, d + 5e-10, d + 2e-9, 0.5 * d, 2.0 * d):
            if need <= 1e-6:
                continue
            for dmax in (need, need + 0.05):
                ref = fc.pair_distance(ma, xa, mb, xb, dmax=dmax, stop=1e-6, certify=True)
                got = fc.pair_distance(ma, xa, mb, xb, dmax=dmax, stop=1e-6, certify=True, tie=1e-9, decide=need)
                v_ref = ref["ta"] >= 0 and ref["dist"] <= need
                v_got = got["ta"] >= 0 and got["dist"] <= need
                flips += v_ref != v_got
                n += 1
                if ref["within"]:
                    assert got["within"] and 0 <= got["dist"] - ref["dist"] <= 1e-9 + 1e-15
                assert got["lower"] <= d + 1e-12
    assert flips == 0, flips
    print(f"  {n} limit questions around the true distance: {flips} verdicts differ from the plain search")
