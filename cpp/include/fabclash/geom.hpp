// geom.hpp: small vector types and the triangle-level primitives.
//
// The only narrow-phase primitive the engine needs is the exact squared distance
// between two triangles (0 when they touch or intersect) plus a pair of witness
// points.  Hard clashes, contact and clearance violations are all thresholds on
// that one number, so there is a single code path to verify.
#pragma once

#include "common.hpp"

namespace fc {

template <class T>
struct Vec3 {
    T x, y, z;
    Vec3() = default;
    FC_HD Vec3(T a, T b, T c) : x(a), y(b), z(c) {}
    FC_HD T operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    FC_HD T& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
};

template <class T>
FC_HD inline Vec3<T> operator+(const Vec3<T>& a, const Vec3<T>& b) { return Vec3<T>(a.x + b.x, a.y + b.y, a.z + b.z); }
template <class T>
FC_HD inline Vec3<T> operator-(const Vec3<T>& a, const Vec3<T>& b) { return Vec3<T>(a.x - b.x, a.y - b.y, a.z - b.z); }
template <class T>
FC_HD inline Vec3<T> operator*(const Vec3<T>& a, T s) { return Vec3<T>(a.x * s, a.y * s, a.z * s); }
template <class T>
FC_HD inline T dot(const Vec3<T>& a, const Vec3<T>& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T>
FC_HD inline Vec3<T> cross(const Vec3<T>& a, const Vec3<T>& b) {
    return Vec3<T>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
template <class T>
FC_HD inline T len2(const Vec3<T>& a) { return dot(a, a); }

// ---------------------------------------------------------------------------
// Closest point on segment [a,b] to p.
template <class T>
FC_HD inline Vec3<T> closest_on_segment(const Vec3<T>& p, const Vec3<T>& a, const Vec3<T>& b) {
    const Vec3<T> ab = b - a;
    const T e = dot(ab, ab);
    if (!(e > T(0))) return a;
    T t = dot(p - a, ab) / e;
    t = t < T(0) ? T(0) : (t > T(1) ? T(1) : t);
    return a + ab * t;
}

// Closest point on triangle (a,b,c) to p.  Voronoi-region method (Ericson,
// "Real-Time Collision Detection", 5.1.5): no square roots, one division, and it
// degrades gracefully on sliver triangles.  Zero-area triangles fall back to the
// three edges so the result is always a point of the triangle (never NaN).
template <class T>
FC_HD inline Vec3<T> closest_on_triangle(const Vec3<T>& p, const Vec3<T>& a, const Vec3<T>& b, const Vec3<T>& c) {
    const Vec3<T> ab = b - a, ac = c - a, ap = p - a;
    const T d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= T(0) && d2 <= T(0)) return a;
    const Vec3<T> bp = p - b;
    const T d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= T(0) && d4 <= d3) return b;
    // Each edge test also requires a non-zero edge length (the denominator is |edge|^2).
    // A zero-length edge must not claim its region: with a == b every term below is 0,
    // the inequalities all hold, and returning `a` would ignore the real edge a-c.
    // (Found by the exact-arithmetic oracle on a triangle with two equal vertices.)
    const T vc = d1 * d4 - d3 * d2;
    if (vc <= T(0) && d1 >= T(0) && d3 <= T(0) && (d1 - d3) > T(0)) return a + ab * (d1 / (d1 - d3));
    const Vec3<T> cp = p - c;
    const T d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= T(0) && d5 <= d6) return c;
    const T vb = d5 * d2 - d1 * d6;
    if (vb <= T(0) && d2 >= T(0) && d6 <= T(0) && (d2 - d6) > T(0)) return a + ac * (d2 / (d2 - d6));
    const T va = d3 * d6 - d5 * d4;
    if (va <= T(0) && (d4 - d3) >= T(0) && (d5 - d6) >= T(0) && ((d4 - d3) + (d5 - d6)) > T(0))
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    const T sum = va + vb + vc;
    if (!(sum > T(0))) {
        // Degenerate (zero-area) triangle: best of the three edges.
        Vec3<T> q = closest_on_segment(p, a, b);
        T best = len2(p - q);
        const Vec3<T> q2 = closest_on_segment(p, b, c);
        const T e2 = len2(p - q2);
        if (e2 < best) { best = e2; q = q2; }
        const Vec3<T> q3 = closest_on_segment(p, c, a);
        if (len2(p - q3) < best) q = q3;
        return q;
    }
    const T inv = T(1) / sum;
    return a + ab * (vb * inv) + ac * (vc * inv);
}

// Is x (assumed to lie in the plane of A) inside triangle A?  n is A's unnormalised
// normal.  Boundary counts as inside: touching is distance 0.
template <class T>
FC_HD inline bool point_in_tri(const Vec3<T>& x, const Vec3<T>* A, const Vec3<T>& n) {
    return dot(cross(A[1] - A[0], x - A[0]), n) >= T(0) && dot(cross(A[2] - A[1], x - A[1]), n) >= T(0) &&
           dot(cross(A[0] - A[2], x - A[2]), n) >= T(0);
}

// Candidate from an edge pair: the unconstrained critical point of the two lines,
// accepted only when it lies inside both segments.  All cases where an endpoint is
// involved are covered by the six vertex-triangle tests, so no clamping logic is
// needed here.  Any accepted candidate is the distance between two real points of
// the triangles, hence always a valid upper bound.
//
// Numerics.  For two long edges that are almost parallel (angle th) the textbook
// formula, with the determinant a*e - b*b, loses the critical point: its relative
// error grows like eps / th^2, and a 50 m edge pair at 1e-5 rad came out 12 um too far
// in double precision (measured against exact rational arithmetic).  Two changes fix it:
//   * the parameters are computed from cross products, n = d1 x d2, whose relative
//     error grows only like eps / th;
//   * the point on the second edge is not taken from its own parameter but as the
//     projection of the first point onto that edge.  The two points are then mutually
//     closest to first order, so an error dx in the position along the edges changes
//     the distance by about dx * th at most, i.e. eps * length whatever the angle.
template <class T>
FC_HD inline void edge_edge_candidate(const Vec3<T>& p1, const Vec3<T>& q1, const Vec3<T>& p2, const Vec3<T>& q2, T& best,
                                      Vec3<T>& pa, Vec3<T>& pb) {
    const Vec3<T> d1 = q1 - p1, d2 = q2 - p2;
    const Vec3<T> n = cross(d1, d2);
    const T nn = dot(n, n);
    if (!(nn > T(0))) return;  // parallel or degenerate: endpoints decide
    const Vec3<T> w = p2 - p1;
    const T s = dot(cross(w, d2), n);  // feet of the common perpendicular: p1 + d1 * s/nn
    const T t = dot(cross(w, d1), n);  //                                   p2 + d2 * t/nn
    if (s < T(0) || s > nn || t < T(0) || t > nn) return;
    const Vec3<T> c1 = p1 + d1 * (s / nn);
    T u = dot(c1 - p2, d2) / dot(d2, d2);  // nn > 0 implies |d2| > 0
    u = u < T(0) ? T(0) : (u > T(1) ? T(1) : u);
    const Vec3<T> c2 = p2 + d2 * u;
    const T d = len2(c1 - c2);
    if (d < best) {
        best = d;
        pa = c1;
        pb = c2;
    }
}

// Exact squared distance between triangles A and B (both given in one frame).
// Returns 0 when they touch or intersect.  pa is a point of A and pb a point of B
// realising the returned distance.
//
// Correctness argument: for disjoint triangles the minimum is attained either with
// a vertex of one triangle (vertex-triangle tests) or at interior points of one
// edge of each (edge-edge critical point).  Intersecting, non-coplanar triangles
// always have an edge of one piercing the other (pierce tests); coplanar overlap
// reduces to the first two cases.
template <class T>
FC_HD inline T tri_tri_dist2(const Vec3<T>* A, const Vec3<T>* B, Vec3<T>& pa, Vec3<T>& pb) {
    const Vec3<T> nA = cross(A[1] - A[0], A[2] - A[0]);
    const Vec3<T> nB = cross(B[1] - B[0], B[2] - B[0]);
    T sB[3], sA[3];
    for (int i = 0; i < 3; ++i) {
        sB[i] = dot(nA, B[i] - A[0]);  // B's vertices against plane(A)
        sA[i] = dot(nB, A[i] - B[0]);  // A's vertices against plane(B)
    }
    const bool bOneSide = (sB[0] > T(0) && sB[1] > T(0) && sB[2] > T(0)) || (sB[0] < T(0) && sB[1] < T(0) && sB[2] < T(0));
    const bool aOneSide = (sA[0] > T(0) && sA[1] > T(0) && sA[2] > T(0)) || (sA[0] < T(0) && sA[1] < T(0) && sA[2] < T(0));
    if (!bOneSide && !aOneSide) {
        for (int i = 0; i < 3; ++i) {
            const int j = i == 2 ? 0 : i + 1;
            if ((sB[i] > T(0) && sB[j] < T(0)) || (sB[i] < T(0) && sB[j] > T(0))) {
                const Vec3<T> x = B[i] + (B[j] - B[i]) * (sB[i] / (sB[i] - sB[j]));
                if (point_in_tri(x, A, nA)) {
                    pa = x;
                    pb = x;
                    return T(0);
                }
            }
        }
        for (int i = 0; i < 3; ++i) {
            const int j = i == 2 ? 0 : i + 1;
            if ((sA[i] > T(0) && sA[j] < T(0)) || (sA[i] < T(0) && sA[j] > T(0))) {
                const Vec3<T> x = A[i] + (A[j] - A[i]) * (sA[i] / (sA[i] - sA[j]));
                if (point_in_tri(x, B, nB)) {
                    pa = x;
                    pb = x;
                    return T(0);
                }
            }
        }
    }
    T best = fc_huge(T(0));
    for (int i = 0; i < 3; ++i) {
        const Vec3<T> c = closest_on_triangle(A[i], B[0], B[1], B[2]);
        const T d = len2(A[i] - c);
        if (d < best) {
            best = d;
            pa = A[i];
            pb = c;
        }
    }
    for (int i = 0; i < 3; ++i) {
        const Vec3<T> c = closest_on_triangle(B[i], A[0], A[1], A[2]);
        const T d = len2(B[i] - c);
        if (d < best) {
            best = d;
            pa = c;
            pb = B[i];
        }
    }
    if (best > T(0)) {
        for (int i = 0; i < 3; ++i) {
            const int i2 = i == 2 ? 0 : i + 1;
            for (int j = 0; j < 3; ++j) {
                const int j2 = j == 2 ? 0 : j + 1;
                edge_edge_candidate(A[i], A[i2], B[j], B[j2], best, pa, pb);
            }
        }
    }
    return best;
}

// A lower bound on the distance between two triangles that does not depend on how the
// witness points were found: the gap between the triangles' projections onto the
// direction pa -> pb.  For any direction that gap is at most the true distance, and
// for the true closest points it equals it.  So a search may be trusted as far as its
// own witness proves: this is what lets the float32 filter clear a pair even though
// float32 cannot resolve every configuration (two long, almost parallel edges are the
// classic case: the interior critical point is lost and only the end points remain).
// Rounding: six dot products of differences from pa, i.e. a few ulps of the triangles'
// extent, covered by the filter band.
template <class T>
FC_HD inline T tri_gap_lower_bound(const Vec3<T>* A, const Vec3<T>* B, const Vec3<T>& pa, const Vec3<T>& pb) {
    const Vec3<T> u = pb - pa;
    const T n2 = dot(u, u);
    if (!(n2 > T(0))) return T(0);
    T amax = dot(u, A[0] - pa), bmin = dot(u, B[0] - pa);
    for (int i = 1; i < 3; ++i) {
        amax = fc_max(amax, dot(u, A[i] - pa));
        bmin = fc_min(bmin, dot(u, B[i] - pa));
    }
    const T gap = bmin - amax;
    return gap > T(0) ? gap / fc_sqrt(n2) : T(0);
}

}  // namespace fc
