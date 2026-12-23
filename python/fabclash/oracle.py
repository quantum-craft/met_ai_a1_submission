"""Independent reference implementations used only for verification.

``exact_tri_tri_dist2`` computes the squared distance between two triangles in exact
rational arithmetic (``fractions.Fraction``).  Any IEEE double converts to a Fraction
without loss, so this is a true ground truth for the C++ kernel, including every
degenerate configuration (touching, coplanar, parallel edges, zero-area triangles).

It deliberately uses a different decomposition from the C++ code: here the distance
is the minimum over the six (edge of one triangle, other triangle) pairs with a full
segment-segment routine, whereas the C++ kernel uses pierce tests + six
vertex-triangle tests + nine edge-edge *interior* critical points.
"""
from __future__ import annotations

from fractions import Fraction as Fr

import numpy as np


def _v(p):
    return (Fr(p[0]), Fr(p[1]), Fr(p[2]))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _clamp01(t):
    return Fr(0) if t < 0 else (Fr(1) if t > 1 else t)


def point_seg_d2(p, a, b):
    ab = _sub(b, a)
    e = _dot(ab, ab)
    if e == 0:
        d = _sub(p, a)
        return _dot(d, d)
    t = _clamp01(_dot(_sub(p, a), ab) / e)
    d = _sub(p, _add(a, _mul(ab, t)))
    return _dot(d, d)


def seg_seg_d2(p1, q1, p2, q2):
    """Exact squared distance between two segments (any degeneracy allowed)."""
    best = min(point_seg_d2(p1, p2, q2), point_seg_d2(q1, p2, q2), point_seg_d2(p2, p1, q1), point_seg_d2(q2, p1, q1))
    d1, d2, r = _sub(q1, p1), _sub(q2, p2), _sub(p1, p2)
    a, e, b = _dot(d1, d1), _dot(d2, d2), _dot(d1, d2)
    den = a * e - b * b
    if den > 0:
        c, f = _dot(d1, r), _dot(d2, r)
        s = (b * f - c * e) / den
        t = (a * f - b * c) / den
        if 0 <= s <= 1 and 0 <= t <= 1:
            w = _sub(_add(p1, _mul(d1, s)), _add(p2, _mul(d2, t)))
            best = min(best, _dot(w, w))
    return best


def _inside(x, a, b, c, n):
    """x is in the plane of (a,b,c); boundary counts as inside."""
    return (
        _dot(_cross(_sub(b, a), _sub(x, a)), n) >= 0
        and _dot(_cross(_sub(c, b), _sub(x, b)), n) >= 0
        and _dot(_cross(_sub(a, c), _sub(x, c)), n) >= 0
    )


def point_tri_d2(p, a, b, c):
    n = _cross(_sub(b, a), _sub(c, a))
    nn = _dot(n, n)
    if nn > 0:
        h = _dot(n, _sub(p, a))
        x = _sub(p, _mul(n, h / nn))
        if _inside(x, a, b, c, n):
            return h * h / nn
    return min(point_seg_d2(p, a, b), point_seg_d2(p, b, c), point_seg_d2(p, c, a))


def seg_tri_d2(p, q, a, b, c):
    n = _cross(_sub(b, a), _sub(c, a))
    if _dot(n, n) > 0:
        sp, sq = _dot(n, _sub(p, a)), _dot(n, _sub(q, a))
        if sp * sq < 0:
            x = _add(p, _mul(_sub(q, p), sp / (sp - sq)))
            if _inside(x, a, b, c, n):
                return Fr(0)
    return min(
        point_tri_d2(p, a, b, c),
        point_tri_d2(q, a, b, c),
        seg_seg_d2(p, q, a, b),
        seg_seg_d2(p, q, b, c),
        seg_seg_d2(p, q, c, a),
    )


def exact_tri_tri_dist2(A, B) -> Fr:
    """Exact squared distance between triangles A and B (3x3 array-likes)."""
    a = [_v(p) for p in A]
    b = [_v(p) for p in B]
    best = None
    for i in range(3):
        d = seg_tri_d2(a[i], a[(i + 1) % 3], b[0], b[1], b[2])
        best = d if best is None else min(best, d)
        if best == 0:
            return best
        d = seg_tri_d2(b[i], b[(i + 1) % 3], a[0], a[1], a[2])
        best = min(best, d)
        if best == 0:
            return best
    return best


def sampled_tri_tri_dist2(A, B, n: int = 40) -> float:
    """Dense barycentric sampling: an upper bound on the distance, used to sanity
    check the exact oracle itself."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    m = u + v <= 1.0 + 1e-12
    u, v = u[m], v[m]
    w = 1.0 - u - v
    pa = u[:, None] * A[0] + v[:, None] * A[1] + w[:, None] * A[2]
    pb = u[:, None] * B[0] + v[:, None] * B[1] + w[:, None] * B[2]
    d = pa[:, None, :] - pb[None, :, :]
    return float(np.min(np.einsum("ijk,ijk->ij", d, d)))


# --------------------------------------------------------------------------- meshes


def brute_mesh_distance(va, ta, xa, vb, tb, xb) -> float:
    """O(n*m) minimum distance between two placed meshes using the exact oracle.
    Only usable for tiny meshes; returns a float."""
    va = np.asarray(va, dtype=np.float64) @ np.asarray(xa)[:3, :3].T + np.asarray(xa)[:3, 3]
    vb = np.asarray(vb, dtype=np.float64) @ np.asarray(xb)[:3, :3].T + np.asarray(xb)[:3, 3]
    best = None
    for t in np.asarray(ta):
        for s in np.asarray(tb):
            d = exact_tri_tri_dist2(va[t], vb[s])
            best = d if best is None else min(best, d)
    return float(best) ** 0.5
