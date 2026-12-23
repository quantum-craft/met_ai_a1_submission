"""Scenario 2 at the level of one object pair: what does an exact clearance query cost,
how does it compare with FCL (the standard open-source proximity library), and how
accurate is it?

Families (all single-threaded, double precision):
  torus / torus    two non-convex curved solids at a random relative orientation
  parallel pipes   two 8 m pipes side by side: the whole length is at the minimum distance,
                   the known worst case for exact distance search
  nested spheres   one shell inside another: every triangle is near the minimum

    python bench/bench_pair.py
"""
import time

import numpy as np

from common import fc, machine, save
from fabclash import shapes

try:
    import fcl
except ImportError:  # the baseline is optional
    fcl = None


def best_time(fn, min_time=0.2, max_reps=200):
    best, total, reps, out = float("inf"), 0.0, 0, None
    while total < min_time and reps < max_reps:
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
        total += dt
        reps += 1
    return best, out


def fcl_object(V, T, X):
    m = fcl.BVHModel()
    m.beginModel(len(V), len(T))
    m.addSubModel(V, T.astype(np.int64))
    m.endModel()
    return fcl.CollisionObject(m, fcl.Transform(X[:3, :3], X[:3, 3]))


def place_at_gap(MA, XA, MB, XB0, direction, target):
    """Slide B along `direction` until the exact distance is `target` (bisection)."""
    def dist(t):
        X = XB0.copy()
        X[:3, 3] += t * direction
        return fc.pair_distance(MA, XA, MB, X)["dist"], X
    lo, hi = 0.0, 0.0
    step = 0.05
    while dist(hi)[0] < target:   # too close: move away
        lo, hi, step = hi, hi + step, step * 2
    step = 0.05
    while dist(lo)[0] >= target:  # too far: move in
        hi, lo, step = lo, lo - step, step * 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if dist(mid)[0] < target:
            lo = mid
        else:
            hi = mid
    return dist(hi)[1]


def families(rng):
    for nu, nv in ((32, 16), (128, 64), (512, 256)):
        VT = shapes.torus(1.0, 0.3, nu, nv)
        XA = shapes.xform((3.0, -2.0, 1.0), (0.3, 0.2, 0.1))
        XB0 = XA @ shapes.xform((0.0, 0.0, 0.0), tuple(rng.uniform(-1.2, 1.2, 3)))
        XB0[:3, 3] = XA[:3, 3] + XA[:3, :3] @ np.array([2.0, 0.3, 0.2])  # outside, touching range
        yield "torus / torus", VT, VT, XA, XB0, XA[:3, :3] @ np.array([1.0, 0.0, 0.0]), (0.001, 0.01, 0.1)
    for seg, stacks in ((16, 8), (64, 64), (256, 256)):
        VT = shapes.cylinder(0.05, 8.0, seg, stacks, axis=0)
        XA = shapes.xform((10.0, 5.0, 2.0), (0.0, 0.0, 0.4))
        XB0 = XA @ shapes.xform((0.0, 0.1, 0.0), (0.37, 0.0, 0.0))  # parallel, rolled about its own axis
        yield "parallel pipes", VT, VT, XA, XB0, XA[:3, :3] @ np.array([0.0, 1.0, 0.0]), (0.001, 0.01, 0.07)
    for nu, nv in ((24, 12), (96, 48), (384, 192)):
        A = shapes.sphere(1.0, nu, nv)
        B = shapes.sphere(0.9, nu, nv)
        XA = shapes.xform((-4.0, 2.0, 7.0), (0.1, 0.2, 0.3))
        XB0 = XA @ shapes.xform((0.0, 0.0, 0.0), (0.5, 0.4, 0.3))
        yield "nested spheres", A, B, XA, XB0, None, (None,)


def main():
    rng = np.random.default_rng(3)
    rows = []
    print(f"{'family':>15} {'tris/mesh':>9} {'gap mm':>8} | {'distance':>9} {'viol?':>9} {'viol+dist':>9} {'clear?':>9} | {'FCL dist':>9} {'FCL coll':>9} | {'tri tests':>9} {'|ours-FCL|':>10}")
    for name, (VA, TA), (VB, TB), XA, XB0, direction, gaps in families(rng):
        MA, MB = fc.Mesh(VA, TA), fc.Mesh(VB, TB)
        for gap in gaps:
            XB = XB0 if gap is None else place_at_gap(MA, XA, MB, XB0, direction, gap)
            t_exact, r = best_time(lambda: fc.pair_distance(MA, XA, MB, XB))
            d = r["dist"]
            # what the checker asks.  Required distance 1.5 d (a violation): yes/no, then the exact
            # distance for the record; required distance 0.5 d (clear): the proof that nothing is closer.
            t_viol, rv = best_time(lambda: fc.pair_distance(MA, XA, MB, XB, dmax=1.5 * d, stop=1.5 * d, certify=True))
            t_rec, rr = best_time(lambda: fc.pair_distance(MA, XA, MB, XB, dmax=1.5 * d, stop=1e-6, certify=True, tie=1e-9))
            t_clear, rc = best_time(lambda: fc.pair_distance(MA, XA, MB, XB, dmax=0.5 * d, stop=0.5 * d, certify=True))
            assert rv["within"] and not rc["within"] and abs(rr["dist"] - d) <= 2e-9
            row = dict(family=name, triangles_a=int(len(TA)), triangles_b=int(len(TB)), gap=float(d), t_exact=t_exact,
                       t_closer_than_1p5d=t_viol, t_exact_within_1p5d=t_rec, t_closer_than_0p5d=t_clear, visits=int(r["visits"]),
                       tri_tests=int(r["tri_tests"]), tri_tests_violating=int(rv["tri_tests"]), tri_tests_record=int(rr["tri_tests"]),
                       tri_tests_clear=int(rc["tri_tests"]))
            if len(TA) * len(TB) <= 4e7:
                row["abs_err_vs_brute_force"] = abs(d - fc.pair_distance_brute(MA, XA, MB, XB)["dist"])
            if fcl is not None:
                oa, ob = fcl_object(VA, TA, XA), fcl_object(VB, TB, XB)
                t_fd, dref = best_time(lambda: fcl.distance(oa, ob, fcl.DistanceRequest(), fcl.DistanceResult()))
                t_fc, _ = best_time(lambda: fcl.collide(oa, ob, fcl.CollisionRequest(), fcl.CollisionResult()))
                row.update(t_fcl_distance=t_fd, t_fcl_collide=t_fc, abs_diff_vs_fcl=abs(d - dref))
            rows.append(row)
            print(f"{name:>15} {len(TA):>9} {d * 1e3:8.3f} | {t_exact * 1e6:7.1f}us {t_viol * 1e6:7.1f}us {t_rec * 1e6:7.1f}us {t_clear * 1e6:7.1f}us | "
                  + (f"{row['t_fcl_distance'] * 1e6:7.1f}us {row['t_fcl_collide'] * 1e6:7.1f}us" if fcl else f"{'n/a':>9} {'n/a':>9}")
                  + f" | {r['tri_tests']:>9} " + (f"{row['abs_diff_vs_fcl']:.2e}" if fcl else ""), flush=True)
    save("pair", dict(machine=machine(), fcl_version=getattr(fcl, "__version__", None) if fcl else None, rows=rows))


if __name__ == "__main__":
    main()
