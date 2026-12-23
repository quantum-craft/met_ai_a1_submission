"""Triangle-triangle distance kernel versus an exact rational-arithmetic oracle.

The oracle (fabclash.oracle) is exact for any double input, so these tests measure
the true numerical error of the C++ kernel, including the nasty configurations a
factory model is full of: coplanar faces, shared edges, touching corners, parallel
edges, slivers and zero-area triangles.
"""
import math

import numpy as np
import pytest

import fabclash as fc
from fabclash import oracle


def _check(A, B, tol_rel=1e-9, label=""):
    """Compare kernel against oracle for arrays of shape (n,3,3). Returns max abs error."""
    d2, pa, pb = fc.tri_tri_dist2(A, B)
    assert np.all(np.isfinite(d2)), label
    worst = 0.0
    for i in range(len(A)):
        exact = math.sqrt(float(oracle.exact_tri_tri_dist2(A[i], B[i])))
        got = math.sqrt(d2[i])
        scale = max(1.0, float(np.max(np.abs(A[i]))), float(np.max(np.abs(B[i]))))
        err = abs(got - exact)
        worst = max(worst, err / scale)
        assert err <= tol_rel * scale, f"{label}[{i}]: kernel={got!r} exact={exact!r}\nA={A[i]!r}\nB={B[i]!r}"
        # witness points must realise the reported distance ...
        assert abs(np.linalg.norm(pa[i] - pb[i]) - got) <= 1e-9 * scale, label
        # ... and must lie on their triangles (distance point->triangle ~ 0)
        for p, T in ((pa[i], A[i]), (pb[i], B[i])):
            pd = math.sqrt(float(oracle.point_tri_d2(*[oracle._v(x) for x in (p, T[0], T[1], T[2])])))
            assert pd <= 1e-9 * scale, f"{label}[{i}]: witness off its triangle by {pd}"
    return worst


def test_oracle_agrees_with_dense_sampling():
    """Guard the guard: the exact oracle must be <= a dense sampled upper bound and
    close to it."""
    rng = np.random.default_rng(1)
    for _ in range(40):
        A, B = rng.uniform(-1, 1, (3, 3)), rng.uniform(-1, 1, (3, 3)) + rng.uniform(-1.5, 1.5, 3)
        exact = float(oracle.exact_tri_tri_dist2(A, B))
        samp = oracle.sampled_tri_tri_dist2(A, B, 60)
        assert exact <= samp + 1e-12
        assert math.sqrt(samp) - math.sqrt(exact) < 0.06  # sampling pitch


def test_integer_lattice_degenerate_cases():
    """Small integer coordinates force touching / coplanar / collinear / zero-area cases."""
    rng = np.random.default_rng(2)
    n = 6000
    A = rng.integers(-2, 3, (n, 3, 3)).astype(np.float64)
    B = rng.integers(-2, 3, (n, 3, 3)).astype(np.float64)
    d2, _, _ = fc.tri_tri_dist2(A, B)
    zero = int(np.sum(d2 == 0.0))
    assert zero > n // 10, "generator should produce many contact cases"
    worst = _check(A, B, tol_rel=1e-12, label="lattice")
    print(f"lattice: n={n} contact={zero} worst_rel_err={worst:.3e}")


def test_exact_zero_iff_exact_contact_on_lattice():
    """On exactly representable inputs the kernel must report 0 exactly when the
    triangles truly touch, and > 0 otherwise (no false 'contact', no missed one)."""
    rng = np.random.default_rng(3)
    n = 4000
    A = rng.integers(-3, 4, (n, 3, 3)).astype(np.float64)
    B = rng.integers(-3, 4, (n, 3, 3)).astype(np.float64)
    d2, _, _ = fc.tri_tri_dist2(A, B)
    for i in range(n):
        exact = oracle.exact_tri_tri_dist2(A[i], B[i])
        if exact == 0:
            assert d2[i] <= 1e-24, f"missed contact: {A[i]!r} {B[i]!r} -> {d2[i]}"
        else:
            assert d2[i] > 0.0, f"false contact: {A[i]!r} {B[i]!r}"


def test_random_general_position():
    rng = np.random.default_rng(4)
    n = 4000
    A = rng.uniform(-1, 1, (n, 3, 3))
    B = rng.uniform(-1, 1, (n, 3, 3)) + rng.uniform(-2, 2, (n, 1, 3))
    worst = _check(A, B, tol_rel=1e-13, label="random")
    print(f"random: worst_rel_err={worst:.3e}")


def test_near_parallel_and_sliver():
    """Ill-conditioned inputs: nearly parallel edges, thin slivers, tiny gaps.
    The kernel is allowed a larger error here (bounded by sqrt(eps)*size, see report)."""
    rng = np.random.default_rng(5)
    n = 3000
    A = rng.uniform(-1, 1, (n, 3, 3))
    B = A + rng.uniform(-1, 1, (n, 1, 3)) * 10.0 ** rng.uniform(-9, -1, (n, 1, 1))  # translated copy: parallel edges
    B += rng.uniform(-1, 1, (n, 3, 3)) * 10.0 ** rng.uniform(-12, -3, (n, 1, 1))  # tiny perturbation
    worst = _check(A, B, tol_rel=2e-8, label="near-parallel")
    # slivers
    C = rng.uniform(-1, 1, (n, 3, 3))
    C[:, 2] = C[:, 0] + (C[:, 1] - C[:, 0]) * rng.uniform(0, 1, (n, 1)) + rng.uniform(-1, 1, (n, 3)) * 1e-9
    D = rng.uniform(-1, 1, (n, 3, 3)) * 0.3
    worst = max(worst, _check(C, D, tol_rel=2e-8, label="sliver"))
    print(f"ill-conditioned: worst_rel_err={worst:.3e}")


def test_large_offsets_like_world_coordinates():
    """Triangles of metre size sitting 500 m from the origin (a fab footprint)."""
    rng = np.random.default_rng(6)
    n = 2000
    off = rng.uniform(-500, 500, (n, 1, 3))
    A = rng.uniform(-1, 1, (n, 3, 3)) + off
    B = rng.uniform(-1, 1, (n, 3, 3)) + off + rng.uniform(-1, 1, (n, 1, 3))
    worst = _check(A, B, tol_rel=1e-13, label="offset")
    print(f"offset-500m: worst_rel_err={worst:.3e} (x500 m = {worst*500:.3e} m)")


def test_symmetry_and_rigid_invariance():
    rng = np.random.default_rng(7)
    n = 5000
    A = rng.uniform(-1, 1, (n, 3, 3))
    B = rng.uniform(-1, 1, (n, 3, 3)) + rng.uniform(-1, 1, (n, 1, 3))
    d_ab, _, _ = fc.tri_tri_dist2(A, B)
    d_ba, _, _ = fc.tri_tri_dist2(B, A)
    assert np.allclose(np.sqrt(d_ab), np.sqrt(d_ba), rtol=0, atol=1e-12)
    # random rotation + translation applied to both
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    t = rng.uniform(-10, 10, 3)
    d_rt, _, _ = fc.tri_tri_dist2(A @ R.T + t, B @ R.T + t)
    assert np.allclose(np.sqrt(d_ab), np.sqrt(d_rt), rtol=0, atol=1e-11)


def test_float32_kernel_error_is_bounded():
    """The float32 instantiation (GPU float mode) must stay within the documented band."""
    rng = np.random.default_rng(8)
    n = 20000
    A = rng.uniform(-1, 1, (n, 3, 3))
    B = rng.uniform(-1, 1, (n, 3, 3)) + rng.uniform(-1, 1, (n, 1, 3))
    d64, _, _ = fc.tri_tri_dist2(A, B)
    d32 = fc.tri_tri_dist2_f32(A, B)
    err = np.abs(np.sqrt(d64) - np.sqrt(d32))
    print(f"float32 kernel: max abs err {err.max():.3e} m on unit-size triangles, p99 {np.quantile(err, 0.99):.3e}")
    assert err.max() < 5e-4


def _crossing_edges(rng, L, theta, gap):
    """Two triangles whose long edges (length L) cross at angle theta, `gap` apart, somewhere
    in the interior of both; the configuration is then rotated so nothing is axis-aligned."""
    from fabclash import shapes

    cx, sb = rng.uniform(-0.4, 0.4, 2) * L
    a = np.array([[-L / 2, 0.0, 0.0], [L / 2, 0.0, 0.0], [0.0, -0.3, -0.3]])
    d = np.array([math.cos(theta), math.sin(theta), 0.0])
    c = np.array([cx, 0.0, gap]) + sb * d
    b = np.stack([c - d * L / 2, c + d * L / 2, c + np.array([0.0, 0.3, 0.3])])
    Rm = shapes.xform(rpy=tuple(rng.uniform(-1, 1, 3)))[:3, :3]
    return a @ Rm.T, b @ Rm.T


def test_long_nearly_parallel_edges_match_exact_arithmetic():
    """The classic weak spot of triangle distance code: two long edges at a tiny angle.
    The textbook edge-edge formula lost the interior critical point there (a 50 m pair came
    out 12 um too far in double precision); the cross-product form must not."""
    rng = np.random.default_rng(21)
    worst = 0.0
    worst_lb = 0.0
    n = 0
    for L in (2.0, 20.0, 50.0):
        for e in np.arange(-13.0, -1.9, 0.5):
            for _ in range(12):
                theta = 10 ** (e + rng.uniform(0, 0.5))
                A, B = _crossing_edges(rng, L, theta, 10 ** rng.uniform(-4, -1))
                up, lo = fc.tri_certified(A[None], B[None])
                exact = math.sqrt(float(oracle.exact_tri_tri_dist2(A, B)))
                worst = max(worst, abs(up[0] - exact))
                assert abs(up[0] - exact) <= 1e-12, (L, theta, up[0], exact)
                # the certified bound never exceeds the truth, and is not uselessly low
                assert lo[0] <= exact + 1e-13, (L, theta, lo[0], exact)
                worst_lb = max(worst_lb, exact - lo[0])
                n += 1
    print(f"near-parallel long edges: n={n} worst |kernel - exact| {worst:.3e} m, certified bound at most {worst_lb:.3e} m below the truth")
    assert worst_lb < 2e-8


def test_certified_bound_never_exceeds_the_distance():
    """tri_gap_lower_bound is what every 'farther than the threshold' verdict rests on.
    double: against the exact oracle.  float32: the bound must stay below the true distance
    plus a few ulps of the coordinate magnitude, far inside the filter band of 64 ulps."""
    rng = np.random.default_rng(22)
    n = 400
    A = rng.uniform(-1, 1, (n, 3, 3))
    B = rng.uniform(-1, 1, (n, 3, 3)) + rng.uniform(-2, 2, (n, 1, 3))
    up, lo = fc.tri_certified(A, B)
    for i in range(n):
        exact = math.sqrt(float(oracle.exact_tri_tri_dist2(A[i], B[i])))
        assert lo[i] <= exact + 1e-14 and exact <= up[i] + 1e-14
        assert exact - lo[i] <= 1e-12 * max(1.0, exact)

    # float32, in bulk, with the validated double kernel as the reference: random pairs,
    # pairs far from the origin, and long nearly parallel edges
    fams = []
    m = 200000
    fams.append(("unit size", rng.uniform(-1, 1, (m, 3, 3)), rng.uniform(-1, 1, (m, 3, 3)) + rng.uniform(-2, 2, (m, 1, 3))))
    off = rng.uniform(-300, 300, (m, 1, 3))
    fams.append(("300 m from the origin", rng.uniform(-1, 1, (m, 3, 3)) + off, rng.uniform(-1, 1, (m, 3, 3)) + rng.uniform(-2, 2, (m, 1, 3)) + off))
    Ax, Bx = [], []
    for _ in range(20000):
        a, b = _crossing_edges(rng, float(rng.choice([2.0, 20.0, 50.0])), 10 ** rng.uniform(-7, -1), 10 ** rng.uniform(-3, -1))
        Ax.append(a)
        Bx.append(b)
    fams.append(("long nearly parallel edges", np.array(Ax), np.array(Bx)))
    eps = float(np.finfo(np.float32).eps)
    for name, A, B in fams:
        d64 = np.sqrt(fc.tri_tri_dist2(A, B)[0])
        up32, lo32 = fc.tri_certified(A, B, f32=True)
        mag = np.maximum(np.abs(A).max(axis=(1, 2)), np.abs(B).max(axis=(1, 2)))
        over = (lo32 - d64) / (eps * mag)      # in ulps of the coordinate magnitude
        raw = up32 - d64
        print(f"float32, {name}: certified bound exceeds the true distance by at most {over.max():.2f} ulp (band: 64); "
              f"the uncertified float32 distance is up to {raw.max() * 1e3:.3f} mm too large")
        assert over.max() < 16.0, name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
