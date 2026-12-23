// filter.hpp: the batch pair filter.
//
// The plant-wide check produces a long list of candidate pairs, most of which turn
// out to be clear.  A filter looks at all of them at once and may declare a pair
// "clear" (no triangle of one object within dmax of the other); whatever it does not
// clear is evaluated by the exact double-precision path as usual.  A filter therefore
// can only save time; it never decides that something *is* a violation.
//
// The filter kernel is the float32 instantiation of pair_query.  float32 is what makes
// it fast on a GPU.  It is safe for three reasons:
//   (a) the pair is evaluated in the local frame of one of the two objects, so
//       coordinates are metres, not hundreds of metres;
//   (b) the kernel never trusts its own distance search: a triangle pair counts as far
//       only if a separating direction proves it (tri_gap_lower_bound), and a pair of
//       BVH nodes only if their boxes prove it; both are lower bounds by construction;
//   (c) dmax is the required distance plus a band that covers what is left, namely the
//       rounding of the data (vertices, relative transform) and of those two bounds.
// A pair that is truly in violation is therefore never cleared (tests/test_gpu.py
// attacks this with near-parallel edges, slivers and far-from-origin placements).
#pragma once

#include <memory>
#include <vector>

#include "mesh.hpp"

namespace fc {

// "Is any triangle of mesh_b, placed by (R, t) in the frame of mesh_a, within dmax
// of mesh_a?"  64 bytes.
struct FilterPair {
    u32 mesh_a, mesh_b;
    float R[9];  // B-local -> A-local, row-major
    float t[3];
    float dmax;
    float slack;  // pruning slack (rounding of the node bounds)
};

enum : u8 {
    kFilterClear = 0,    // proven: nothing within dmax
    kFilterNear = 1,     // something within dmax (as far as float32 can tell)
    kFilterUnknown = 2,  // budget or stack exhausted: no verdict
};

struct FilterStats {
    u64 pairs = 0, clear = 0, near = 0, unknown = 0;
    double t_prepare = 0;  // building the pair list (host)
    double t_filter = 0;   // the filter call as a whole (upload + kernel + download)
    double t_upload = 0, t_kernel = 0, t_download = 0;
};

// How far above the required distance the float32 filter has to look.  m bounds the
// magnitude of every coordinate the kernel handles (both meshes in A's frame).  Per
// coordinate, in units of u = 2^-24 * m (half an ulp of m):
//   vertex rounding 1, rotation rounding 3*sqrt(3), translation rounding 1,
//   evaluating R*x + t 6, the node-box bound 8, the gap bound 12 (six dot products of
//   differences, a division and a square root),
// about 33 u in the worst case if every error pushed the same way; two points are
// involved, so 66 u.  The band is 128 u (= 64 ulps of m), the pruning slack 32 u.
// For an object pair 20 m across that is 0.15 mm.
inline double filter_band(double m) { return 64.0 * 1.1920929e-7 * m; }
inline double filter_slack(double m) { return 16.0 * 1.1920929e-7 * m; }

// The verdict for one pair; shared by the host reference and the CUDA kernel.
template <class T>
FC_HD inline u8 filter_one(const MeshViewT<T>& A, const MeshViewT<T>& B, const FilterPair& p, u32 max_visits, PairStackEntry<T>* stack,
                           int cap) {
    PairParams<T> P;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const T r = T(p.R[3 * i + j]);
            P.X.R[i][j] = r;
            P.X.aR[i][j] = fc_abs(r);
        }
        P.X.t[i] = T(p.t[i]);
    }
    P.dmax = T(p.dmax);
    P.stop = T(p.dmax);
    P.slack = T(p.slack);
    P.seed_ta = kNoTri;
    P.seed_tb = kNoTri;
    P.max_visits = max_visits;
    P.certify = 1;
    P.tie = T(0);
    P.decide = T(0);
    PairOut<T> out;
    pair_query(A, B, P, stack, cap, out);
    if (out.flags & PQ_INCOMPLETE) return kFilterUnknown;
    return out.d2 <= P.dmax * P.dmax ? kFilterNear : kFilterClear;
}

constexpr int kFilterStack = 96;  // fixed traversal stack of the kernel (more than any BVH here needs)

// Host reference implementation (float32, thread pool).  Meshes must have their float
// triangles (Mesh::ensure_float).
void filter_pairs_cpu(const std::vector<std::shared_ptr<Mesh>>& meshes, const FilterPair* pairs, size_t n, u8* flags, u32 max_visits,
                      int threads);

}  // namespace fc
