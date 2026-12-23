// pairquery.hpp: the mesh-pair proximity kernel (simultaneous traversal of two BVHs).
//
// One routine answers every pair-level question the engine asks:
//   * "do these two meshes touch?"            dmax = stop = eps_touch
//   * "is the clearance d violated?"          dmax = stop = d      (any-hit, fastest)
//   * "what is the exact minimum distance?"   dmax = d, stop = eps_touch (branch & bound)
//
// It is a header-only template on the scalar type and carries FC_HD, so the CPU
// build instantiates it with double and the CUDA build with float and/or double.
#pragma once

#include "geom.hpp"

namespace fc {

// BVH node.
//   count > 0 : leaf, triangles [left, left+count)
//   count == 0: inner node, children are nodes left and left+1
// The tree the CPU works on stores its boxes in double, exactly.  That matters more
// than it seems: plants are full of parallel faces standing exactly at the required
// distance, and a box that is a float32 rounding too large can no longer prove such a
// pair clear at the top of the tree, which turns an O(1) answer into a walk over every
// facing triangle.  The float32 copy (rounded outward, 32 bytes) is for the filter.
template <class T>
struct BvhNodeT {
    T lo[3];
    u32 left;
    T hi[3];
    u32 count;
};
using BvhNode = BvhNodeT<double>;
using BvhNodeF = BvhNodeT<float>;

template <class T>
struct MeshViewT {
    const BvhNodeT<T>* nodes;
    const T* tri;  // 9 scalars per triangle, in BVH leaf order
};

// Rigid map from B's local frame into A's local frame: x_A = R * x_B + t.
// Working in A's frame (instead of world coordinates) keeps magnitudes small, which
// is what makes float32 usable on the GPU and double effectively exact on the CPU.
template <class T>
struct RelXf {
    T R[3][3];
    T aR[3][3];  // |R|, for box extents
    T t[3];
};

template <class T>
struct PairStackEntry {
    u32 a, b;
    T lb2;
};

enum : u32 {
    PQ_EARLY_EXIT = 1u,   // stopped because a pair within `stop` was found
    PQ_INCOMPLETE = 2u,   // visit budget or stack exhausted: result is NOT a proof of anything
};

constexpr u32 kNoTri = 0xFFFFFFFFu;

template <class T>
struct PairParams {
    RelXf<T> X;
    T dmax;          // only distances <= dmax are of interest
    T stop;          // return as soon as some pair with distance <= stop is found
    T slack;         // absolute slack added to every pruning test (rounding safety)
    u32 seed_ta;     // optional warm start: a triangle pair to test first (kNoTri = none)
    u32 seed_tb;
    u32 max_visits;  // 0 = unlimited
    // Once a pair within dmax is known, a subtree is skipped unless it could improve on
    // it by more than `tie`.  Without this, two parallel faces closer than required are
    // the worst case of the search: every facing triangle pair ties for the minimum and
    // none can be pruned.  The distance returned is then within `tie` of the minimum.
    //
    // The tolerance never moves a verdict.  The caller's two questions are "is some pair
    // within `decide`?" (a violation) and "is some pair within `stop`?" (touching); a
    // subtree that could still answer one of them with yes is kept whatever `tie` says.
    T tie;
    T decide;
    // Certified mode: a triangle pair counts as farther than `stop` only as far as its
    // witness direction proves (tri_gap_lower_bound).  The distance returned is then
    // never larger than the true one, and equal to it whenever the closest-point search
    // was right, so every "farther than the threshold" verdict rests on lower bounds
    // only: box bounds for what was pruned, projection gaps for what was tested.
    u32 certify;
};

template <class T>
struct PairOut {
    T d2;         // smallest squared distance over all tested triangle pairs (fc_huge if none)
    T lb2;        // smallest squared lower bound over everything that was pruned
    T pa[3];      // witness point on A (A's frame)
    T pb[3];      // witness point on B (A's frame)
    u32 ta, tb;   // witness triangles (BVH order)
    u32 flags;
    u32 visits;
    u32 tri_tests;
};

// Lower bound on the squared distance between node a (A's frame) and node b (B's
// frame).  Two cheap bounds are combined: b's box enclosed by an axis-aligned box in
// A's frame, and vice versa; each is a valid lower bound, so their max is too.  This
// is the 6-face-axis subset of the OBB separating-axis test, generalised to distance.
template <class T>
FC_HD inline T node_pair_lb2(const BvhNodeT<T>& a, const BvhNodeT<T>& b, const RelXf<T>& X) {
    T ca[3], ea[3], cb[3], eb[3];
    for (int k = 0; k < 3; ++k) {
        ca[k] = (T(a.lo[k]) + T(a.hi[k])) * T(0.5);
        ea[k] = (T(a.hi[k]) - T(a.lo[k])) * T(0.5);
        cb[k] = (T(b.lo[k]) + T(b.hi[k])) * T(0.5);
        eb[k] = (T(b.hi[k]) - T(b.lo[k])) * T(0.5);
    }
    T dA = T(0);
    for (int i = 0; i < 3; ++i) {
        const T c = X.R[i][0] * cb[0] + X.R[i][1] * cb[1] + X.R[i][2] * cb[2] + X.t[i];
        const T r = X.aR[i][0] * eb[0] + X.aR[i][1] * eb[1] + X.aR[i][2] * eb[2];
        const T g = fc_abs(c - ca[i]) - (ea[i] + r);
        if (g > T(0)) dA += g * g;
    }
    const T v[3] = {ca[0] - X.t[0], ca[1] - X.t[1], ca[2] - X.t[2]};
    T dB = T(0);
    for (int j = 0; j < 3; ++j) {
        const T c = X.R[0][j] * v[0] + X.R[1][j] * v[1] + X.R[2][j] * v[2];
        const T r = X.aR[0][j] * ea[0] + X.aR[1][j] * ea[1] + X.aR[2][j] * ea[2];
        const T g = fc_abs(c - cb[j]) - (eb[j] + r);
        if (g > T(0)) dB += g * g;
    }
    return fc_max(dA, dB);
}

template <class T>
FC_HD inline T node_diag2(const BvhNodeT<T>& n) {
    const T dx = T(n.hi[0]) - T(n.lo[0]), dy = T(n.hi[1]) - T(n.lo[1]), dz = T(n.hi[2]) - T(n.lo[2]);
    return dx * dx + dy * dy + dz * dz;
}

// Subtrees whose lower bound exceeds this cannot matter any more, given the best pair
// found so far (at squared distance best2 <= dmax^2).
template <class T>
FC_HD inline T prune_threshold(T best2, const PairParams<T>& P) {
    const T b = fc_sqrt(best2);
    const T open = b > P.decide ? fc_max(P.decide, P.stop) : P.stop;  // the next question still open
    return fc_max(b - P.tie, fc_min(open, b)) + P.slack;
}

template <class T>
FC_HD inline void load_tri(const T* p, Vec3<T>* out) {
    out[0] = Vec3<T>(p[0], p[1], p[2]);
    out[1] = Vec3<T>(p[3], p[4], p[5]);
    out[2] = Vec3<T>(p[6], p[7], p[8]);
}

template <class T>
FC_HD inline void load_tri_xf(const T* p, const RelXf<T>& X, Vec3<T>* out) {
    for (int v = 0; v < 3; ++v) {
        const T x = p[3 * v], y = p[3 * v + 1], z = p[3 * v + 2];
        out[v] = Vec3<T>(X.R[0][0] * x + X.R[0][1] * y + X.R[0][2] * z + X.t[0],
                         X.R[1][0] * x + X.R[1][1] * y + X.R[1][2] * z + X.t[1],
                         X.R[2][0] * x + X.R[2][1] * y + X.R[2][2] * z + X.t[2]);
    }
}

// Branch-and-bound over pairs of BVH nodes.  Depth-first, nearer child first, so a
// tight upper bound is found early and everything farther is pruned.
//
// Postconditions (unless PQ_INCOMPLETE is set):
//   * out.d2 is the smallest squared distance among all *tested* triangle pairs.
//   * every untested triangle pair is at squared distance >= out.lb2 (minus slack).
//   * if PQ_EARLY_EXIT is not set and out.d2 <= dmax^2, out.d2 is the exact minimum.
//   * if out.d2 > dmax^2, the true distance is > dmax (certified by out.lb2).
template <class T>
FC_HD inline void pair_query(const MeshViewT<T>& A, const MeshViewT<T>& B, const PairParams<T>& P, PairStackEntry<T>* stack,
                             int cap, PairOut<T>& out) {
    const T dmax2 = P.dmax * P.dmax;
    const T stop2 = P.stop * P.stop;
    T best2 = fc_huge(T(0));
    T lbmin2 = fc_huge(T(0));
    u32 visits = 0, tests = 0, flags = 0;
    out.ta = kNoTri;
    out.tb = kNoTri;
    for (int k = 0; k < 3; ++k) {
        out.pa[k] = T(0);
        out.pb[k] = T(0);
    }

    bool done = false;
    if (P.seed_ta != kNoTri) {
        Vec3<T> At[3], Bt[3], p, q;
        load_tri(A.tri + 9 * (size_t)P.seed_ta, At);
        load_tri_xf(B.tri + 9 * (size_t)P.seed_tb, P.X, Bt);
        best2 = tri_tri_dist2(At, Bt, p, q);
        ++tests;
        out.ta = P.seed_ta;
        out.tb = P.seed_tb;
        for (int k = 0; k < 3; ++k) {
            out.pa[k] = p[k];
            out.pb[k] = q[k];
        }
        if (best2 <= stop2) {
            flags |= PQ_EARLY_EXIT;
            done = true;
        }
    }

    // Pruning threshold: until some pair within dmax is known, everything within dmax
    // matters; after that, only what could beat the best by more than `tie`.
    T cur2 = fc_min(best2, dmax2);
    T thr = best2 <= dmax2 ? prune_threshold(best2, P) : P.dmax + P.slack;
    T thr2 = thr * thr;

    int sp = 0;
    if (!done) {
        const T lb = node_pair_lb2(A.nodes[0], B.nodes[0], P.X);
        if (lb <= thr2) {
            stack[sp].a = 0;
            stack[sp].b = 0;
            stack[sp].lb2 = lb;
            ++sp;
        } else {
            lbmin2 = lb;
        }
    }

    while (sp > 0 && !done) {
        const PairStackEntry<T> e = stack[--sp];
        if (e.lb2 > thr2) {  // the bound tightened after this entry was pushed
            if (e.lb2 < lbmin2) lbmin2 = e.lb2;
            continue;
        }
        ++visits;
        if (P.max_visits != 0 && visits > P.max_visits) {
            flags |= PQ_INCOMPLETE;
            break;
        }
        const BvhNodeT<T>& na = A.nodes[e.a];
        const BvhNodeT<T>& nb = B.nodes[e.b];
        if (na.count != 0 && nb.count != 0) {
            for (u32 ib = 0; ib < nb.count && !done; ++ib) {
                Vec3<T> Bt[3];
                load_tri_xf(B.tri + 9 * (size_t)(nb.left + ib), P.X, Bt);
                T blo[3], bhi[3];
                for (int k = 0; k < 3; ++k) {
                    blo[k] = fc_min(Bt[0][k], fc_min(Bt[1][k], Bt[2][k]));
                    bhi[k] = fc_max(Bt[0][k], fc_max(Bt[1][k], Bt[2][k]));
                }
                for (u32 ia = 0; ia < na.count; ++ia) {
                    Vec3<T> At[3];
                    load_tri(A.tri + 9 * (size_t)(na.left + ia), At);
                    // cheap reject on the two triangles' boxes
                    T g2 = T(0);
                    for (int k = 0; k < 3; ++k) {
                        const T alo = fc_min(At[0][k], fc_min(At[1][k], At[2][k]));
                        const T ahi = fc_max(At[0][k], fc_max(At[1][k], At[2][k]));
                        const T g = fc_max(alo - bhi[k], blo[k] - ahi);
                        if (g > T(0)) g2 += g * g;
                    }
                    if (g2 > thr2) {
                        if (g2 < lbmin2) lbmin2 = g2;
                        continue;
                    }
                    ++tests;
                    Vec3<T> p, q;
                    T d2 = tri_tri_dist2(At, Bt, p, q);
                    if (P.certify != 0 && d2 > stop2) {
                        const T lb = tri_gap_lower_bound(At, Bt, p, q);
                        d2 = fc_min(d2, lb * lb);
                    }
                    if (d2 < best2) {
                        best2 = d2;
                        out.ta = na.left + ia;
                        out.tb = nb.left + ib;
                        for (int k = 0; k < 3; ++k) {
                            out.pa[k] = p[k];
                            out.pb[k] = q[k];
                        }
                        if (best2 < cur2) {
                            cur2 = best2;
                            thr = prune_threshold(best2, P);
                            thr2 = thr * thr;
                        }
                        if (best2 <= stop2) {
                            flags |= PQ_EARLY_EXIT;
                            done = true;
                            break;
                        }
                    }
                }
            }
        } else {
            if (sp + 2 > cap) {  // cannot happen when cap >= depth(A)+depth(B)+2, but never trust that
                flags |= PQ_INCOMPLETE;
                break;
            }
            // Descend the node with the larger box (it has more to gain from splitting).
            const bool splitA = nb.count != 0 || (na.count == 0 && node_diag2(na) >= node_diag2(nb));
            u32 a0, b0, a1, b1;
            if (splitA) {
                a0 = na.left;
                a1 = na.left + 1;
                b0 = b1 = e.b;
            } else {
                a0 = a1 = e.a;
                b0 = nb.left;
                b1 = nb.left + 1;
            }
            T l0 = node_pair_lb2(A.nodes[a0], B.nodes[b0], P.X);
            T l1 = node_pair_lb2(A.nodes[a1], B.nodes[b1], P.X);
            if (l1 < l0) {  // make (a0,b0) the nearer one; it is pushed last, popped first
                const u32 ta = a0, tb = b0;
                a0 = a1;
                b0 = b1;
                a1 = ta;
                b1 = tb;
                const T tl = l0;
                l0 = l1;
                l1 = tl;
            }
            if (l1 <= thr2) {
                stack[sp].a = a1;
                stack[sp].b = b1;
                stack[sp].lb2 = l1;
                ++sp;
            } else if (l1 < lbmin2) {
                lbmin2 = l1;
            }
            if (l0 <= thr2) {
                stack[sp].a = a0;
                stack[sp].b = b0;
                stack[sp].lb2 = l0;
                ++sp;
            } else if (l0 < lbmin2) {
                lbmin2 = l0;
            }
        }
    }

    out.d2 = best2;
    out.lb2 = lbmin2;
    out.flags = flags;
    out.visits = visits;
    out.tri_tests = tests;
}

}  // namespace fc
