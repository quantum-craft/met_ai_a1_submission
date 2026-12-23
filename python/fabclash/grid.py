"""Independent integer-grid audit for translating boxes and triangles.

All coordinates are integer micrometres. This module is opt-in and never
quantizes a floating-point scene implicitly. Distances are squared.

Everything here is exact: integers and ``fractions.Fraction``, no floating point.  It
shares no code with the native engine, which is the point: the tests use it as a
second opinion on the engine's sweep results.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import combinations
from operator import index
from typing import Sequence

def _xyz(values: Sequence) -> tuple:
    """Three exact integers; anything that is not an integer raises TypeError."""
    x, y, z = values
    return index(x), index(y), index(z)


def box_sweep(lo_a: Sequence[int], hi_a: Sequence[int], lo_b: Sequence[int], hi_b: Sequence[int],
              delta_a: Sequence[int], delta_b: Sequence[int] = (0, 0, 0), *, limit: int = 0, bits: int = 30):
    """Return exact minimum d² and the first unsafe time bracket, or None.

    Two axis-aligned boxes translate by ``delta_a`` and ``delta_b`` while t goes from
    0 to 1.  "Unsafe" means their distance is at most ``limit``.

    A hit at t=0 has bracket (0,0). Otherwise the first violation lies
    in (lo,hi], expressed as fractions of the motion. Touch counts.
    ``bits`` is the number of bisection steps that narrow the bracket.
    """
    la, ha, lb, hb, da, db = map(_xyz, (lo_a, hi_a, lo_b, hi_b, delta_a, delta_b))
    limit, bits = index(limit), index(bits)
    if limit < 0 or not 1 <= bits <= 60:
        raise ValueError("invalid limit or precision")
    # One-dimensional separation is max(0, a_lo-b_hi, b_lo-a_hi).
    # Each candidate is a line x + v*t, stored as (x, v); d²(t) is the sum over the
    # axes of the squared maximum, a convex piecewise quadratic in t.
    terms = []
    breaks = {F(0), F(1)}
    for i in range(3):
        if la[i] > ha[i] or lb[i] > hb[i]:
            raise ValueError("inverted box bounds")
        v = da[i] - db[i]
        lines = [(0, 0), (la[i] - hb[i], v), (lb[i] - ha[i], -v)]
        terms.append(lines)
        # The active line of an axis can only change where one of them crosses zero.
        for x, speed in lines[1:]:
            if speed and 0 < F(-x, speed) < 1:
                breaks.add(F(-x, speed))

    def d2(t):
        return sum(max(x + v * t for x, v in axis) ** 2 for axis in terms)

    # Between two breakpoints d² is one quadratic; add its vertex if it lies inside.
    ticks = sorted(breaks)
    for left, right in zip(ticks, ticks[1:]):
        mid = (left + right) / 2
        active = [max(axis, key=lambda line: line[0] + line[1] * mid) for axis in terms]
        curvature = sum(v * v for x, v in active)
        if curvature:
            t = F(-sum(x * v for x, v in active), curvature)
            if left < t < right:
                breaks.add(t)
    best, when = min((d2(t), t) for t in breaks)
    if best > limit ** 2:
        return best, None
    if d2(0) <= limit ** 2:
        return best, (F(0), F(0))
    low, high = F(0), when
    # d² is convex; the right endpoint is an actual witness, including grazing.
    for _ in range(bits):
        mid = (low + high) / 2
        if d2(mid) <= limit ** 2:
            high = mid
        else:
            low = mid
    return best, (low, high)


def triangle_sweep(a: Sequence, b: Sequence, delta_a: Sequence[int] = (0, 0, 0), delta_b: Sequence[int] = (0, 0, 0)):
    """Exact squared minimum between two translating triangle surfaces."""
    a, b = tuple(map(_xyz, a)), tuple(map(_xyz, b))
    if len(a) != 3 or len(b) != 3:
        raise ValueError("expected triangles")
    return _triangle_distance(a, b, sub(_xyz(delta_a), _xyz(delta_b)))


def dot(a: tuple, b: tuple):
    """Scalar product."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: tuple, b: tuple) -> tuple:
    """Vector product."""
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def sub(a: tuple, b: tuple) -> tuple:
    """a - b."""
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def det(a: tuple, b: tuple, c: tuple):
    """Determinant of the 3x3 matrix with rows a, b, c."""
    return dot(a, cross(b, c))


def _triangle_distance(a, b, v):
    """Enumerate *all* simplices of the difference hull by Carathéodory.
    Use barycentric determinants for containment and Gram solves for distances.

    The two triangles, one of them swept along ``v``, come closest where the origin is
    closest to the convex hull of the differences p - q (and p - q + v).  That hull has
    at most 18 corner points, so every point, edge, triangle and tetrahedron spanned
    by them can simply be tried: the answer is the smallest distance found, and zero
    as soon as some tetrahedron contains the origin.
    """
    points = sorted({sub(sub(p, q), offset) for p in a for q in b
                     for offset in [(0, 0, 0), tuple(-x for x in v)]})
    best = min(dot(p, p) for p in points)
    # Closest point on an edge, if it falls strictly inside the edge.
    for p, q in combinations(points, 2):
        e = sub(q, p)
        t, d = -dot(p, e), dot(e, e)
        if 0 < t < d:
            best = min(best, dot(p, p) - F(t * t, d))
    # Closest point on a triangle, if it falls inside the triangle.
    for p, q, r in combinations(points, 3):
        e, f = sub(q, p), sub(r, p)
        u, w, h = dot(e, e), dot(e, f), dot(f, f)
        a1, a2 = -dot(p, e), -dot(p, f)
        d, x, y = u * h - w * w, h * a1 - w * a2, u * a2 - w * a1
        if d and x >= 0 and y >= 0 and x + y <= d:
            best = min(best, dot(p, p) - F(x * a1 + y * a2, d))
    # Origin strictly inside a tetrahedron: the surfaces pass through each other.
    if best:
        for p, q, r, s in combinations(points, 4):
            weights = det(q, r, s), -det(p, r, s), det(p, q, s), -det(p, q, r)
            if min(weights) > 0 or max(weights) < 0:
                return 0
    return best
