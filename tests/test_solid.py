"""Solid-aware queries: winding numbers, point distance, containment, and the
contact-versus-penetration verdict.  Every expected value here is known in closed form."""
from itertools import combinations

import numpy as np
import pytest

import fabclash as fc
from fabclash import shapes

EPS_T = 1e-6
EPS_D = 5e-4
UNKNOWN = -1000000


def _mesh(vt, **kw):
    return fc.Mesh(vt[0], vt[1], **kw)


def _flip(vt):
    return vt[0], np.ascontiguousarray(vt[1][:, ::-1])


I4 = np.eye(4)


# ----------------------------------------------------------------------------- winding
def test_winding_box_random_and_lattice_points():
    rng = np.random.default_rng(1)
    size = np.array([2.0, 1.0, 0.6])
    for subdiv in (1, 4, 9):
        m = _mesh(shapes.box(size, subdiv=subdiv))
        P = rng.uniform(-1.5, 1.5, (4000, 3))
        # Lattice points: aligned with mesh vertices, edges and face diagonals, which is
        # where a carelessly chosen ray hits an edge or a vertex exactly.
        g = np.linspace(-1.0, 1.0, 9)
        L = np.stack(np.meshgrid(g, g * 0.5, g * 0.3, indexing="ij"), -1).reshape(-1, 3) * 0.999
        P = np.vstack([P, L, L + 1e-7])
        margin = np.max(np.abs(P) - size / 2, axis=1)  # >0 outside, <0 inside (Chebyshev)
        keep = np.abs(margin) > 1e-6
        w = m.winding(P[keep])
        assert np.all(w != UNKNOWN)
        assert np.array_equal(w != 0, margin[keep] < 0)
        assert set(np.unique(w)) <= {0, 1}


def test_winding_torus_and_sphere():
    rng = np.random.default_rng(2)
    R, r = 1.0, 0.3
    m = _mesh(shapes.torus(R, r, nu=96, nv=48))
    P = rng.uniform(-1.5, 1.5, (6000, 3)) * np.array([1.0, 1.0, 0.4])
    sd = np.sqrt((np.hypot(P[:, 0], P[:, 1]) - R) ** 2 + P[:, 2] ** 2) - r
    keep = np.abs(sd) > 0.01  # the faceted torus differs from the analytic one near the surface
    w = m.winding(P[keep])
    assert np.array_equal(w != 0, sd[keep] < 0)
    # the hole of the torus is outside
    assert m.winding(np.array([[0.0, 0.0, 0.0]]))[0] == 0

    m = _mesh(shapes.sphere(1.0, nu=64, nv=32))
    P = rng.uniform(-1.3, 1.3, (4000, 3))
    sd = np.linalg.norm(P, axis=1) - 1.0
    keep = np.abs(sd) > 0.01
    assert np.array_equal(m.winding(P[keep]) != 0, sd[keep] < 0)


def test_winding_inverted_overlapping_and_hollow():
    box = shapes.box((1, 1, 1))
    inner = np.array([[0.1, 0.2, -0.1]])
    assert _mesh(box).winding(inner)[0] == 1
    inv = _mesh(_flip(box))
    assert inv.closed and inv.winding(inner)[0] == -1  # inverted solid: still "inside"

    # two overlapping solids in one object: the overlap has winding 2 (parity would say "outside")
    two = _mesh(shapes.merge([box, shapes.box((1, 1, 1), center=(0.6, 0, 0))]))
    assert two.closed and two.num_components == 2
    assert two.winding(np.array([[0.3, 0.0, 0.0], [-0.3, 0.0, 0.0], [0.9, 0.0, 0.0], [2.0, 0.0, 0.0]])).tolist() == [2, 1, 1, 0]

    # a hollow shell: the cavity is outside the solid
    shell = _mesh(shapes.merge([shapes.box((2, 2, 2)), _flip(shapes.box((1, 1, 1)))]))
    assert shell.closed
    assert shell.winding(np.array([[0.0, 0.0, 0.0], [0.75, 0.0, 0.0], [1.5, 0.0, 0.0]])).tolist() == [0, 1, 0]

    # an open surface is not a solid
    V, T = box
    assert not fc.Mesh(V, T[:-1]).closed

    # solids sharing a whole face (welded, non-manifold edges) are still a valid closed surface
    stacked = _mesh(shapes.merge([box, shapes.box((1, 1, 1), center=(0, 0, 1.0))]))
    assert stacked.closed
    assert stacked.winding(np.array([[0.2, 0.1, 0.3], [0.2, 0.1, 1.2], [0.2, 0.1, 1.7]])).tolist() == [1, 1, 0]


def test_point_distance_matches_brute_force():
    rng = np.random.default_rng(3)
    V, T = shapes.torus(1.0, 0.3, nu=24, nv=12)
    m = fc.Mesh(V, T)
    P = rng.uniform(-2, 2, (60, 3))
    got = m.point_distance(P)
    tri = V[T]  # (m,3,3)
    for i, p in enumerate(P):
        deg = np.repeat(np.repeat(p[None, None, :], 3, axis=1), len(T), axis=0)
        d2, _, _ = fc.tri_tri_dist2(deg, tri)
        assert abs(got[i] - np.sqrt(d2.min())) < 1e-12


def test_interior_points_are_inside_and_deep():
    for vt in (shapes.box((2, 1, 0.5)), shapes.torus(1.0, 0.3), shapes.cylinder(0.3, 2.0), shapes.sphere(0.7)):
        m = _mesh(vt)
        pts = m.interior
        assert len(pts) >= 1
        assert np.all(m.winding(pts[:, :3]) != 0)
        assert np.allclose(m.point_distance(pts[:, :3]), pts[:, 3], atol=1e-12)
        assert np.all(pts[:, 3] > 0.02)


# ----------------------------------------------------------------------------- containment
def test_contains_component():
    big = _mesh(shapes.box((4, 4, 4)))
    small = _mesh(shapes.box((0.5, 0.5, 0.5)))
    assert fc.contains_component(big, I4, small, shapes.xform((1.0, 0.5, -0.3), (0.3, 0.2, 0.1))) == 1
    assert fc.contains_component(big, I4, small, shapes.xform((5.0, 0.0, 0.0))) == 0
    assert fc.contains_component(small, shapes.xform((5.0, 0, 0)), big, I4) == 0

    torus = _mesh(shapes.torus(1.0, 0.3, nu=48, nv=24))
    ball = _mesh(shapes.sphere(0.1))
    assert fc.contains_component(torus, I4, ball, shapes.xform((0.0, 0.0, 0.0))) == 0  # in the hole: not inside the solid
    assert fc.contains_component(torus, I4, ball, shapes.xform((1.0, 0.0, 0.0))) == 1  # inside the tube

    shell = _mesh(shapes.merge([shapes.box((2, 2, 2)), _flip(shapes.box((1, 1, 1)))]))
    assert fc.contains_component(shell, I4, ball, I4) == 0  # in the cavity
    assert fc.contains_component(shell, I4, ball, shapes.xform((0.75, 0.0, 0.0))) == 1  # in the wall material

    # an object made of two parts, only one of which is swallowed
    two = _mesh(shapes.merge([shapes.sphere(0.1), shapes.sphere(0.1, center=(10.0, 0, 0))]))
    assert two.num_components == 2
    assert fc.contains_component(big, I4, two, I4) == 1
    assert fc.contains_component(big, I4, two, shapes.xform((-20.0, 0, 0))) == 0


# ----------------------------------------------------------------------------- contact vs penetration
def _verdict(a, xa, b, xb, eps_d=EPS_D):
    hard, _, _ = fc.penetration_exceeds(a, xa, b, xb, EPS_T, eps_d)
    return hard


def _both_orders_and_frames(rng, a, xa, b, xb, expect, eps_d=EPS_D, what=""):
    """The verdict must not depend on argument order or on where the pair is in the world."""
    for trial in range(4):
        W = np.eye(4) if trial == 0 else shapes.random_rotation(rng)
        if trial:
            W[:3, 3] = rng.uniform(-300, 300, 3)
        assert _verdict(a, W @ xa, b, W @ xb, eps_d) == expect, (what, trial, "a,b")
        assert _verdict(b, W @ xb, a, W @ xa, eps_d) == expect, (what, trial, "b,a")


def _floor(subdiv=1, size=(40.0, 40.0, 1.0)):
    # top face exactly at z = 0
    return _mesh(shapes.box(size, center=(0, 0, -size[2] / 2), subdiv=subdiv))


def _resting_objects(rng):
    """(mesh, height) pairs whose local z range is exactly [0, height]."""
    h = float(rng.uniform(0.3, 2.0))
    kind = rng.choice(["box", "boxfine", "cyl"])
    if kind == "box":
        vt = shapes.box((rng.uniform(0.3, 2), rng.uniform(0.3, 2), h))
    elif kind == "boxfine":
        vt = shapes.box((rng.uniform(0.3, 2), rng.uniform(0.3, 2), h), subdiv=int(rng.integers(2, 9)))
    else:
        vt = shapes.cylinder(rng.uniform(0.2, 0.8), h, seg=int(rng.integers(8, 40)), stacks=int(rng.integers(1, 4)))
    V, T = vt
    V = V.copy()
    V[:, 2] -= V[:, 2].min()  # bottom exactly at 0
    return fc.Mesh(V, T), h


def test_resting_contact_is_never_hard():
    """Soundness: an object standing exactly on a floor touches it over a whole face
    (thousands of coplanar triangle pairs) but penetrates nowhere."""
    rng = np.random.default_rng(10)
    floors = [_floor(1), _floor(7), _floor(40)]
    for it in range(60):
        obj, _ = _resting_objects(rng)
        floor = floors[it % 3]
        x = shapes.xform((rng.uniform(-10, 10), rng.uniform(-10, 10), 0.0), (0, 0, rng.uniform(0, 6.3)))
        assert fc.pair_distance(obj, x, floor, I4)["dist"] < 1e-12  # coplanar contact: ~1e-16, not exactly 0
        _both_orders_and_frames(rng, obj, x, floor, I4, False, what=f"rest {it}")


@pytest.mark.parametrize("sink,expect", [(0.4 * EPS_D, False), (3 * EPS_D, True), (20 * EPS_D, True), (400 * EPS_D, True)])
def test_sunk_into_floor(sink, expect):
    rng = np.random.default_rng(11)
    floors = [_floor(1), _floor(7), _floor(40)]
    for it in range(30):
        obj, _ = _resting_objects(rng)
        x = shapes.xform((rng.uniform(-10, 10), rng.uniform(-10, 10), -sink), (0, 0, rng.uniform(0, 6.3)))
        _both_orders_and_frames(rng, obj, x, floors[it % 3], I4, expect, what=f"sink {sink} {it}")


def test_wall_contact_and_side_penetration():
    rng = np.random.default_rng(12)
    wall = _mesh(shapes.box((0.3, 6.0, 4.0), center=(-0.15, 0, 2.0)))  # face exactly at x = 0
    for subdiv in (1, 5):
        V, T = shapes.box((1.0, 0.8, 1.2), subdiv=subdiv)
        V = V.copy()
        V[:, 0] -= V[:, 0].min()
        cab = fc.Mesh(V, T)
        _both_orders_and_frames(rng, cab, shapes.xform((0.0, 0.5, 1.0)), wall, I4, False, what="against wall")
        _both_orders_and_frames(rng, cab, shapes.xform((-0.004, 0.5, 1.0)), wall, I4, True, what="4 mm into wall")


def test_duct_through_wall_without_opening():
    """Large flat triangles on both sides and not a single vertex of either object
    inside the other: only the probes along the intersection curve can see this."""
    rng = np.random.default_rng(13)
    wall = _mesh(shapes.box((6.0, 0.3, 4.0)))
    duct = _mesh(shapes.box((0.5, 10.0, 0.4)))
    pipe = _mesh(shapes.cylinder(0.15, 8.0, seg=16, axis=1))
    for obj in (duct, pipe):
        for it in range(8):
            x = shapes.xform((rng.uniform(-2, 2), rng.uniform(-3, 3), rng.uniform(-1, 1)), (0, rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4)))
            assert fc.pair_distance(obj, x, wall, I4)["dist"] < 1e-12
            _both_orders_and_frames(rng, obj, x, wall, I4, True, what=f"through wall {it}")


def test_edges_cutting_into_each_other():
    """Two ridges crossing like a plus sign.  The deepest point lies in the middle of an
    edge; no vertex is inside.  Ridge A is the top edge of a cube rolled 45 degrees
    about x, ridge B the bottom edge of a cube rolled 45 degrees about y."""
    rng = np.random.default_rng(14)
    cube = _mesh(shapes.box((1, 1, 1)))
    xa = shapes.xform(rpy=(np.pi / 4, 0, 0))
    h = np.sqrt(0.5)

    def pose_b(p):  # ridges overlap by p along z
        return shapes.xform((0.0, 0.0, 2 * h - p), (0, np.pi / 4, 0))

    # deepest point of one ridge inside the other wedge: p * sin(45 deg)
    _both_orders_and_frames(rng, cube, xa, cube, pose_b(0.3 * EPS_D), False, what="edge-edge shallow")
    _both_orders_and_frames(rng, cube, xa, cube, pose_b(4 * EPS_D), True, what="edge-edge 4 eps")
    _both_orders_and_frames(rng, cube, xa, cube, pose_b(100 * EPS_D), True, what="edge-edge deep")
    # where exactly does the verdict flip? (informational: theory says p*sin45 = eps_depth, i.e. p = 1.414 eps)
    lo, hi = 0.3 * EPS_D, 4 * EPS_D
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if _verdict(cube, xa, cube, pose_b(mid)):
            hi = mid
        else:
            lo = mid
    print(f"\n[edge-edge] verdict flips at overlap p = {hi / EPS_D:.3f} * eps_depth (true depth {hi * h / EPS_D:.3f} * eps_depth)")
    assert hi * h >= EPS_D * (1 - 1e-9)  # never Hard below the tolerance (soundness)
    assert hi <= 2.6 * EPS_D


# ----------------------------------------------------------------------------- an independent oracle for convex solids
# For two convex polytopes the penetration is known exactly.  Inside a convex solid
# {n_i . x <= o_i} the depth of a point is min_i (o_i - n_i . x), so the deepest point of
# the other solid's surface is the optimum of a small linear programme per face, solved
# here by enumerating the vertices of its feasible region.  Nothing of the engine is used.
_COMB = {}


def _lp_max_last(G, h):
    """Maximum of the last variable over {x : G x <= h}, for a batch: G (B, m, d), h (B, m)."""
    m, d = G.shape[1], G.shape[2]
    if (m, d) not in _COMB:
        _COMB[(m, d)] = np.array(list(combinations(range(m), d)))
    idx = _COMB[(m, d)]
    A, b = G[:, idx, :], h[:, idx]
    ok = np.abs(np.linalg.det(A)) > 1e-10
    x = np.zeros(A.shape[:-1])
    x[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    feasible = ok & np.all(np.einsum("bmd,bkd->bkm", G, x) <= h[:, None, :] + 1e-10, axis=-1)
    return np.where(feasible, x[..., -1], -np.inf).max(axis=1)


class _Convex:
    """A convex solid: the polytope itself for the oracle, and a (possibly finer) mesh of it for the engine."""

    def __init__(self, coarse, fine):
        self.V, self.T = coarse
        P = self.V[self.T]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        o = np.einsum("ij,ij->i", n, P[:, 0])
        _, keep = np.unique(np.round(np.c_[n, o], 8), axis=0, return_index=True)
        self.n, self.o = n[keep], o[keep]
        self.mesh = fc.Mesh(fine[0], fine[1])
        self.radius = float(np.linalg.norm(self.V, axis=1).max())

    def world(self, X):
        n = self.n @ X[:3, :3].T
        return (self.V @ X[:3, :3].T + X[:3, 3])[self.T], n, self.o + n @ X[:3, 3]


def _surface_depth(P, n, o):
    """Largest depth inside the solid {n . x <= o} reached by a point of the triangles P."""
    p0, e1, e2 = P[:, 0], P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    m = len(n)
    G = np.zeros((len(P), m + 3, 3))  # unknowns: the two edge coordinates of the point, and the depth t
    h = np.zeros((len(P), m + 3))
    G[:, :m, 0], G[:, :m, 1], G[:, :m, 2] = e1 @ n.T, e2 @ n.T, 1.0
    h[:, :m] = o[None, :] - p0 @ n.T
    G[:, m], G[:, m + 1], G[:, m + 2] = (-1, 0, 0), (0, -1, 0), (1, 1, 0)
    h[:, m + 2] = 1.0
    return float(_lp_max_last(G, h).max())


def _exact_penetration(a, XA, b, XB):
    """(deepest point of either surface inside the other solid, radius of the largest ball inside both)."""
    PA, nA, oA = a.world(XA)
    PB, nB, oB = b.world(XB)
    depth = max(_surface_depth(PA, nB, oB), _surface_depth(PB, nA, oA))
    n, o = np.r_[nA, nB], np.r_[oA, oB]
    return depth, float(_lp_max_last(np.c_[n, np.ones(len(n))][None], o[None])[0])


def _random_convex(rng):
    kind = rng.integers(3)
    if kind == 0:
        size = rng.uniform(0.3, 3.0, 3)
        return _Convex(shapes.box(size), shapes.box(size, subdiv=int(rng.choice([1, 1, 2, 5]))))
    if kind == 1:  # a prism with few sides: sharp vertical edges
        r, h, seg = rng.uniform(0.2, 1.0), rng.uniform(0.3, 3.0), int(rng.choice([3, 4, 5, 6, 8]))
    else:  # a pipe
        r, h, seg = rng.uniform(0.03, 0.15), rng.uniform(2.0, 6.0), int(rng.choice([6, 8]))
    return _Convex(shapes.cylinder(r, h, seg=seg), shapes.cylinder(r, h, seg=seg, stacks=int(rng.choice([1, 3]))))


def _place_at_depth(rng, a, b, kind, target):
    """Slide b towards a until the exact penetration depth equals `target` (bisection on the oracle)."""
    if kind == "generic":
        XB, d = shapes.random_rotation(rng), rng.normal(size=3)
    elif kind == "aligned":  # faces parallel to faces: sinking, and sliding corner into corner
        XB = shapes.yaw4(int(rng.integers(4)))
        d = np.eye(3)[rng.integers(3)] * rng.choice([-1, 1]) if rng.random() < 0.5 else rng.normal(size=3)
    else:  # turned about one axis only: edges parallel to faces
        XB, d = shapes.xform(rpy=tuple(np.eye(3)[rng.integers(3)] * rng.uniform(0, 6.3))), rng.normal(size=3)
    d = d / np.linalg.norm(d)
    off = rng.uniform(-0.3, 0.3, 3) * min(a.radius, b.radius)

    def at(s):
        X = XB.copy()
        X[:3, 3] = off + s * d
        return X

    lo, hi = 0.0, a.radius + b.radius + 1.0
    if _exact_penetration(a, np.eye(4), b, at(lo))[0] < target:
        return None
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _exact_penetration(a, np.eye(4), b, at(mid))[0] >= target:
            lo = mid
        else:
            hi = mid
    return at(lo)


def test_penetration_verdict_against_exact_depth_of_convex_solids():
    """Random boxes, prisms and pipes pushed into each other to a prescribed depth, in three
    kinds of relative orientation, half of them somewhere far away in a turned world frame.

    Soundness: Hard is never reported unless the solids really overlap by more than
    eps_depth (a surface point that deep inside the other solid, or a ball of that radius
    inside both).  Completeness: every penetration deeper than 1.26 * eps_depth is
    reported.  Between the two lies the band the probes do not resolve: an edge passing
    through a wedge is probed 1.5 * eps_depth behind the face it enters, which proves a
    thick overlap only from 1.25 * eps_depth on (see test_edges_cutting_into_each_other)."""
    rng = np.random.default_rng(18)
    ratios = [0.2, 0.6, 0.9, 0.98, 1.02, 1.1, 1.2, 1.27, 1.4, 1.6, 2.0, 3.0, 5.0, 10.0, 40.0, 200.0]
    n = 0
    deepest_missed, shallowest_found = 0.0, np.inf
    for it in range(270):
        a, b = _random_convex(rng), _random_convex(rng)
        XB = _place_at_depth(rng, a, b, ("generic", "aligned", "one-axis")[it % 3], float(rng.choice(ratios)) * EPS_D)
        if XB is None:
            continue
        XA = np.eye(4)
        if it % 2:
            W = shapes.random_rotation(rng)
            W[:3, 3] = rng.uniform(-300, 300, 3)
            XA, XB = W @ XA, W @ XB
        depth, inradius = _exact_penetration(a, XA, b, XB)
        hard = _verdict(a.mesh, XA, b.mesh, XB)
        assert _verdict(b.mesh, XB, a.mesh, XA) == hard, (it, "argument order")
        n += 1
        if hard:
            assert max(depth, inradius) > EPS_D * (1 - 1e-6), (it, "Hard without a thick overlap", depth / EPS_D, inradius / EPS_D)
            shallowest_found = min(shallowest_found, depth / EPS_D)
        else:
            assert depth <= 1.26 * EPS_D, (it, "penetration not reported", depth / EPS_D)
            deepest_missed = max(deepest_missed, depth / EPS_D)
    print(f"\n[convex oracle] {n} configurations: no Hard below eps_depth; shallowest reported {shallowest_found:.3f} * eps_depth, "
          f"deepest not reported {deepest_missed:.3f} * eps_depth")
    assert n > 200 and shallowest_found < 1.05 and deepest_missed > 0.9  # the sample straddles the threshold


def test_duplicates_and_near_duplicates():
    rng = np.random.default_rng(15)
    for vt in (shapes.box((1.2, 0.8, 2.0), subdiv=3), shapes.cylinder(0.4, 1.5, seg=24, stacks=2), shapes.torus(1.0, 0.3)):
        m = _mesh(vt)
        x = shapes.xform((3.0, -2.0, 1.0), (0.2, 0.4, 1.0))
        _both_orders_and_frames(rng, m, x, m, x, True, what="exact duplicate")
        x2 = x.copy()
        x2[:3, 3] += [0.001, 0.0, 0.0]
        _both_orders_and_frames(rng, m, x, m, x2, True, what="duplicate shifted 1 mm")


def test_sphere_on_plane_and_tilted_box():
    rng = np.random.default_rng(16)
    floor = _floor(1)
    V, T = shapes.sphere(0.5, nu=32, nv=16)
    ball = fc.Mesh(V, T)  # poles exactly at z = +-0.5
    _both_orders_and_frames(rng, ball, shapes.xform((1.0, 2.0, 0.5)), floor, I4, False, what="ball tangent")
    _both_orders_and_frames(rng, ball, shapes.xform((1.0, 2.0, 0.495)), floor, I4, True, what="ball sunk 5 mm")

    # a box balanced on one edge: line contact
    cube = _mesh(shapes.box((1, 1, 1)))
    x = shapes.xform((0, 0, np.sqrt(0.5)), (np.pi / 4, 0, 0))
    d = fc.pair_distance(cube, x, floor, I4)["dist"]
    assert d < 1e-12
    x[2, 3] -= d + 1e-13  # make sure it touches despite rounding
    _both_orders_and_frames(rng, cube, x, floor, I4, False, what="edge on floor")
    x[2, 3] -= 0.003
    _both_orders_and_frames(rng, cube, x, floor, I4, True, what="edge 3 mm into floor")


def test_open_sheets():
    """Open surfaces have no inside; they are treated as thin sheets."""
    rng = np.random.default_rng(17)
    quad = (np.array([[-1.0, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
    sheet = _mesh(quad)
    assert not sheet.closed
    upright = shapes.xform((0, 0, 0), (np.pi / 2, 0, 0))  # the sheet turned into the x-z plane
    _both_orders_and_frames(rng, sheet, I4, sheet, upright, True, what="sheets crossing")
    standing = shapes.xform((0, 0, 1.0), (np.pi / 2, 0, 0))  # lower edge exactly on the other sheet
    assert fc.pair_distance(sheet, I4, sheet, standing)["dist"] < 1e-12
    _both_orders_and_frames(rng, sheet, I4, sheet, standing, False, what="sheet standing on sheet")
    # a sheet slicing through a solid is seen from the solid's side
    cube = _mesh(shapes.box((1, 1, 1)))
    _both_orders_and_frames(rng, sheet, I4, cube, I4, True, what="sheet through cube")
    _both_orders_and_frames(rng, sheet, I4, cube, shapes.xform((0, 0, 0.5)), False, what="cube standing on sheet")


def test_cost_is_local_to_the_contact():
    """A small object on a plant-sized, finely tessellated slab must not pay for the
    slab: the walk only visits what is near the contact."""
    floor = _floor(120, size=(240.0, 240.0, 1.0))  # 172,800 triangles
    obj = _mesh(shapes.box((1.0, 1.0, 1.0), center=(0, 0, 0.5), subdiv=4))
    hard, pairs, probes = fc.penetration_exceeds(obj, shapes.xform((3.3, -7.1, 0.0)), floor, I4, EPS_T, EPS_D)
    assert not hard
    assert probes < 2000 and pairs < 2000, (pairs, probes)
    print(f"\n[local cost] floor {floor.num_tris} tris: touching pairs={pairs}, probes={probes}")
