// mesh.cpp: asset construction and the host-side pair query wrappers.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "fabclash/mesh.hpp"
#include "fabclash/meshquery.hpp"

namespace fc {

Xform Xform::identity() {
    Xform X;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) X.R[i][j] = i == j ? 1.0 : 0.0;
        X.t[i] = 0.0;
    }
    return X;
}

bool Xform::usable() const {
    for (int i = 0; i < 3; ++i) {
        if (!(std::fabs(t[i]) <= kMaxCoordinate)) return false;  // written so that a NaN fails
        for (int j = 0; j < 3; ++j)
            if (!(std::fabs(R[i][j]) <= 1.0 + 1e-6)) return false;
    }
    return true;
}

Xform Xform::from_matrix4(const double* m) {
    for (int i = 0; i < 16; ++i)
        if (!std::isfinite(m[i])) throw std::invalid_argument("Xform: the transform has a NaN or infinite entry");
    if (std::fabs(m[12]) > 1e-9 || std::fabs(m[13]) > 1e-9 || std::fabs(m[14]) > 1e-9 || std::fabs(m[15] - 1.0) > 1e-9)
        throw std::invalid_argument("Xform: the last row of the transform must be (0, 0, 0, 1)");
    for (int i = 0; i < 3; ++i)
        if (std::fabs(m[4 * i + 3]) > kMaxCoordinate) throw std::invalid_argument("Xform: the translation is out of range");
    Xform X;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) X.R[i][j] = m[4 * i + j];
        X.t[i] = m[4 * i + 3];
    }
    // The engine measures distances in local frames, which is only valid for rigid
    // placements.  Scale must be baked into the asset.
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0;
            for (int k = 0; k < 3; ++k) s += X.R[k][i] * X.R[k][j];
            if (std::fabs(s - (i == j ? 1.0 : 0.0)) > 1e-6)
                throw std::invalid_argument("Xform: transform is not rigid (rotation part is not orthonormal)");
        }
    const double det = X.R[0][0] * (X.R[1][1] * X.R[2][2] - X.R[1][2] * X.R[2][1]) -
                       X.R[0][1] * (X.R[1][0] * X.R[2][2] - X.R[1][2] * X.R[2][0]) +
                       X.R[0][2] * (X.R[1][0] * X.R[2][1] - X.R[1][1] * X.R[2][0]);
    if (!(det > 0)) throw std::invalid_argument("Xform: transform is a reflection, not a rotation");
    // Re-orthonormalise the rows (Gram-Schmidt) so that inputs that are orthonormal
    // only to float32 accuracy become exactly rigid in double.
    auto norm = [](double* v) {
        const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        v[0] /= l;
        v[1] /= l;
        v[2] /= l;
    };
    norm(X.R[0]);
    double d01 = X.R[1][0] * X.R[0][0] + X.R[1][1] * X.R[0][1] + X.R[1][2] * X.R[0][2];
    for (int k = 0; k < 3; ++k) X.R[1][k] -= d01 * X.R[0][k];
    norm(X.R[1]);
    X.R[2][0] = X.R[0][1] * X.R[1][2] - X.R[0][2] * X.R[1][1];
    X.R[2][1] = X.R[0][2] * X.R[1][0] - X.R[0][0] * X.R[1][2];
    X.R[2][2] = X.R[0][0] * X.R[1][1] - X.R[0][1] * X.R[1][0];
    return X;
}

void Xform::apply(const double* p, double* out) const {
    const double x = p[0], y = p[1], z = p[2];
    out[0] = R[0][0] * x + R[0][1] * y + R[0][2] * z + t[0];
    out[1] = R[1][0] * x + R[1][1] * y + R[1][2] * z + t[1];
    out[2] = R[2][0] * x + R[2][1] * y + R[2][2] * z + t[2];
}

namespace {

struct PosKey {
    u64 a, b, c;
    bool operator==(const PosKey& o) const { return a == o.a && b == o.b && c == o.c; }
};
struct PosHash {
    // Regular grids and doubles promoted from float often have identical low
    // mantissa bits. Mix each axis into the low bits used by power-of-two
    // bucket counts. Equality still compares all three exact coordinate keys.
    static u64 mix(u64 x) noexcept {
        // SplitMix64 finalizer (Stafford variant 13).
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }
    size_t operator()(const PosKey& k) const noexcept {
        const u64 h = mix(k.a + 0x9e3779b97f4a7c15ull);
        return static_cast<size_t>(mix(mix(h ^ k.b) ^ k.c));
    }
};
inline u64 bits_of(double x) {
    if (x == 0.0) x = 0.0;  // fold -0 into +0
    u64 u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

// One representative vertex per connected component (union-find over welded vertices).
std::vector<u32> component_reps(const std::vector<u32>& tri_v, u32 num_verts) {
    std::vector<u32> parent(num_verts);
    for (u32 i = 0; i < num_verts; ++i) parent[i] = i;
    auto find = [&](u32 x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (size_t t = 0; t + 2 < tri_v.size(); t += 3) {
        const u32 r0 = find(tri_v[t]);
        for (int e = 1; e < 3; ++e) {
            const u32 r = find(tri_v[t + e]);
            if (r != r0) parent[r] = r0;
        }
    }
    std::vector<u32> reps;
    for (u32 i = 0; i < num_verts; ++i)
        if (find(i) == i) reps.push_back(i);
    return reps;
}

// Closed, consistently oriented 2-cycle: every edge is traversed as often in one
// direction as in the other (the boundary of the surface is empty).  This is exactly
// the condition under which the signed ray-crossing count is independent of the ray,
// i.e. under which "inside" is well defined.  It is deliberately weaker than
// "2-manifold": solids that share an edge or a face pattern are still fine.
bool is_closed(const std::vector<u32>& tri_v) {
    std::unordered_map<u64, int> edges;
    edges.reserve(tri_v.size() * 2);
    size_t used = 0;
    for (size_t t = 0; t + 2 < tri_v.size(); t += 3) {
        const u32 v[3] = {tri_v[t], tri_v[t + 1], tri_v[t + 2]};
        if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0]) continue;  // degenerate, carries no surface
        ++used;
        for (int e = 0; e < 3; ++e) {
            const u32 a = v[e], b = v[(e + 1) % 3];
            if (a < b)
                ++edges[(static_cast<u64>(a) << 32) | b];
            else
                --edges[(static_cast<u64>(b) << 32) | a];
        }
    }
    if (used == 0) return false;
    for (const auto& kv : edges)
        if (kv.second != 0) return false;
    return true;
}

template <class T>
std::vector<PairStackEntry<T>>& tls_stack() {
    thread_local std::vector<PairStackEntry<T>> s;
    return s;
}

// Absolute slack for pruning comparisons: a generous multiple of the rounding error
// of the node-pair bound, which is proportional to the coordinate magnitudes involved.
template <class T>
T pair_slack(const Mesh& A, const Mesh& B, const RelXf<T>& X, double eps) {
    const double m = A.max_abs + B.max_abs + std::fabs(static_cast<double>(X.t[0])) + std::fabs(static_cast<double>(X.t[1])) +
                     std::fabs(static_cast<double>(X.t[2]));
    return static_cast<T>(64.0 * eps * m);
}

template <class T>
PairAnswer finish(const PairOut<T>& o, const PairParams<T>& P, const Xform& XA) {
    PairAnswer r;
    r.incomplete = (o.flags & PQ_INCOMPLETE) != 0;
    r.visits = o.visits;
    r.tri_tests = o.tri_tests;
    r.ta = o.ta;
    r.tb = o.tb;
    const bool any = o.ta != kNoTri;
    const double best = any ? std::sqrt(static_cast<double>(o.d2)) : std::numeric_limits<double>::infinity();
    r.dist = best;
    r.within = any && static_cast<double>(o.d2) <= static_cast<double>(P.dmax) * static_cast<double>(P.dmax);
    const bool early = (o.flags & PQ_EARLY_EXIT) != 0;
    r.exact = r.within && !early && !r.incomplete;
    if (r.incomplete || early) {
        r.lower = 0.0;
    } else {
        const double pruned = static_cast<double>(o.lb2) >= static_cast<double>(fc_huge(T(0)))
                                  ? std::numeric_limits<double>::infinity()
                                  : std::max(0.0, std::sqrt(static_cast<double>(o.lb2)) - static_cast<double>(P.slack));
        r.lower = std::min(best, pruned);
    }
    if (any) {
        const double pa[3] = {static_cast<double>(o.pa[0]), static_cast<double>(o.pa[1]), static_cast<double>(o.pa[2])};
        const double pb[3] = {static_cast<double>(o.pb[0]), static_cast<double>(o.pb[1]), static_cast<double>(o.pb[2])};
        XA.apply(pa, r.pa);
        XA.apply(pb, r.pb);
    }
    return r;
}

}  // namespace

void Mesh::build(const double* verts, size_t nv, const u32* tris, size_t nt, int max_leaf) {
    if (nt == 0 || nv == 0) throw std::invalid_argument("Mesh: empty mesh");
    if (nt > 0x7FFFFFFFull) throw std::invalid_argument("Mesh: too many triangles");
    for (size_t i = 0; i < 3 * nt; ++i)
        if (tris[i] >= nv) throw std::invalid_argument("Mesh: triangle index out of range");
    for (size_t i = 0; i < 3 * nv; ++i)
        if (!std::isfinite(verts[i])) throw std::invalid_argument("Mesh: non-finite vertex coordinate");

    std::vector<Box3d> boxes(nt);
    for (size_t t = 0; t < nt; ++t) {
        Box3d& b = boxes[t];
        for (int k = 0; k < 3; ++k) {
            const double a = verts[3 * static_cast<size_t>(tris[3 * t]) + k];
            const double c = verts[3 * static_cast<size_t>(tris[3 * t + 1]) + k];
            const double d = verts[3 * static_cast<size_t>(tris[3 * t + 2]) + k];
            b.lo[k] = std::min(a, std::min(c, d));
            b.hi[k] = std::max(a, std::max(c, d));
        }
    }
    std::vector<u32> order;
    build_bvh(boxes.data(), static_cast<u32>(nt), max_leaf, nodes, order, depth);

    num_tris = static_cast<u32>(nt);
    this->max_leaf = max_leaf;
    tri.resize(9 * nt);
    tri_id = order;
    for (int k = 0; k < 3; ++k) {
        lo[k] = std::numeric_limits<double>::infinity();
        hi[k] = -std::numeric_limits<double>::infinity();
    }
    for (size_t i = 0; i < nt; ++i) {
        const u32 t = order[i];
        for (int v = 0; v < 3; ++v)
            for (int k = 0; k < 3; ++k) {
                const double x = verts[3 * static_cast<size_t>(tris[3 * static_cast<size_t>(t) + v]) + k];
                tri[9 * i + 3 * v + k] = x;
                lo[k] = std::min(lo[k], x);
                hi[k] = std::max(hi[k], x);
            }
    }
    max_abs = 0;
    for (int k = 0; k < 3; ++k) {
        sphere_c[k] = 0.5 * (lo[k] + hi[k]);
        max_abs = std::max(max_abs, std::max(std::fabs(lo[k]), std::fabs(hi[k])));
    }
    max_edge = 0;
    for (size_t i = 0; i < nt; ++i) {
        const double* v = tri.data() + 9 * i;
        for (int a = 0; a < 3; ++a) {
            const int b = a == 2 ? 0 : a + 1;
            const double dx = v[3 * a] - v[3 * b], dy = v[3 * a + 1] - v[3 * b + 1], dz = v[3 * a + 2] - v[3 * b + 2];
            max_edge = std::max(max_edge, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
    }
    double r2 = 0;
    for (size_t i = 0; i < 3 * nt; ++i) {
        const double dx = tri[3 * i] - sphere_c[0], dy = tri[3 * i + 1] - sphere_c[1], dz = tri[3 * i + 2] - sphere_c[2];
        r2 = std::max(r2, dx * dx + dy * dy + dz * dz);
    }
    sphere_r = std::sqrt(r2);

    // Welded topology.  Vertices are welded by exact position, because exported meshes
    // are often unindexed (every triangle carrying its own three vertices).
    {
        std::unordered_map<PosKey, u32, PosHash> map;
        map.reserve(std::min(nv, 3 * nt) * 2);
        std::vector<u32> wid(nv, kNoTri);
        tri_v.resize(3 * nt);
        vpos.clear();
        for (size_t i = 0; i < nt; ++i) {
            const u32 t = order[i];
            for (int v = 0; v < 3; ++v) {
                const u32 iv = tris[3 * static_cast<size_t>(t) + v];
                if (wid[iv] == kNoTri) {
                    const double* p = verts + 3 * static_cast<size_t>(iv);
                    const PosKey k{bits_of(p[0]), bits_of(p[1]), bits_of(p[2])};
                    auto it = map.find(k);
                    if (it == map.end()) {
                        it = map.emplace(k, static_cast<u32>(vpos.size() / 3)).first;
                        vpos.insert(vpos.end(), {p[0], p[1], p[2]});
                    }
                    wid[iv] = it->second;
                }
                tri_v[3 * i + v] = wid[iv];
            }
        }
        num_verts = static_cast<u32>(vpos.size() / 3);
    }
    v_off.assign(static_cast<size_t>(num_verts) + 1, 0);
    for (const u32 id : tri_v) ++v_off[static_cast<size_t>(id) + 1];
    for (size_t v = 0; v < num_verts; ++v) v_off[v + 1] += v_off[v];
    v_tri.resize(tri_v.size());
    {
        std::vector<u32> cur(v_off.begin(), v_off.end() - 1);
        for (size_t i = 0; i < nt; ++i)
            for (int v = 0; v < 3; ++v) v_tri[cur[tri_v[3 * i + v]]++] = static_cast<u32>(i);
    }
    closed = is_closed(tri_v);
    comp_rep = component_reps(tri_v, num_verts);
    trif.clear();
    nodesf.clear();
    compute_interior_points(*this);
    compute_obb(*this);
}

void Mesh::ensure_float() {
    // Scene forks share immutable geometry and this lazily materialised view.
    static std::mutex init;
    std::lock_guard<std::mutex> lock(init);
    if (trif.size() == tri.size() && nodesf.size() == nodes.size()) return;
    trif.resize(tri.size());
    for (size_t i = 0; i < tri.size(); ++i) trif[i] = static_cast<float>(tri[i]);
    // The float boxes must contain the float triangles as well as the exact ones; a
    // coordinate rounds to a float between its two float neighbours, so rounding the
    // exact bounds outward covers both.
    const float inf = std::numeric_limits<float>::infinity();
    nodesf.resize(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (int k = 0; k < 3; ++k) {
            float lo_f = static_cast<float>(nodes[i].lo[k]), hi_f = static_cast<float>(nodes[i].hi[k]);
            if (static_cast<double>(lo_f) > nodes[i].lo[k]) lo_f = std::nextafter(lo_f, -inf);
            if (static_cast<double>(hi_f) < nodes[i].hi[k]) hi_f = std::nextafter(hi_f, inf);
            nodesf[i].lo[k] = lo_f;
            nodesf[i].hi[k] = hi_f;
        }
        nodesf[i].left = nodes[i].left;
        nodesf[i].count = nodes[i].count;
    }
}

PairAnswer pair_distance(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double dmax, double stop, u32 seed_ta,
                         u32 seed_tb, u32 max_visits, bool certify, double tie, double decide) {
    PairParams<double> P;
    P.X = make_rel<double>(XA, XB);
    P.dmax = dmax;
    P.stop = stop;
    P.slack = pair_slack<double>(A, B, P.X, DBL_EPSILON);
    P.seed_ta = seed_ta;
    P.seed_tb = seed_ta == kNoTri ? kNoTri : seed_tb;
    P.max_visits = max_visits;
    P.certify = certify ? 1u : 0u;
    P.tie = tie;
    P.decide = decide;
    auto& st = tls_stack<double>();
    const size_t need = static_cast<size_t>(A.depth) + static_cast<size_t>(B.depth) + 8;
    if (st.size() < need) st.resize(need);
    PairOut<double> o;
    pair_query(A.view(), B.view(), P, st.data(), static_cast<int>(st.size()), o);
    return finish(o, P, XA);
}

PairAnswer pair_distance_f32(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double dmax, double stop) {
    if (A.trif.size() != A.tri.size() || B.trif.size() != B.tri.size() || A.nodesf.size() != A.nodes.size() ||
        B.nodesf.size() != B.nodes.size())
        throw std::logic_error("pair_distance_f32: call Mesh::ensure_float() first");
    PairParams<float> P;
    P.X = make_rel<float>(XA, XB);
    P.dmax = static_cast<float>(dmax);
    P.stop = static_cast<float>(stop);
    P.slack = pair_slack<float>(A, B, P.X, FLT_EPSILON);
    P.seed_ta = kNoTri;
    P.seed_tb = kNoTri;
    P.max_visits = 0;
    P.certify = 0;
    P.tie = 0.0f;
    P.decide = 0.0f;
    auto& st = tls_stack<float>();
    const size_t need = static_cast<size_t>(A.depth) + static_cast<size_t>(B.depth) + 8;
    if (st.size() < need) st.resize(need);
    PairOut<float> o;
    pair_query(A.viewf(), B.viewf(), P, st.data(), static_cast<int>(st.size()), o);
    return finish(o, P, XA);
}

PairAnswer pair_distance_brute(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double certify_above) {
    const RelXf<double> X = make_rel<double>(XA, XB);
    PairAnswer r;
    double best = std::numeric_limits<double>::infinity();
    Vec3<double> bp(0, 0, 0), bq(0, 0, 0);
    std::vector<Vec3<double>> bt(3 * static_cast<size_t>(B.num_tris));
    for (u32 j = 0; j < B.num_tris; ++j) load_tri_xf(B.tri.data() + 9 * static_cast<size_t>(j), X, &bt[3 * static_cast<size_t>(j)]);
    for (u32 i = 0; i < A.num_tris; ++i) {
        Vec3<double> At[3];
        load_tri(A.tri.data() + 9 * static_cast<size_t>(i), At);
        for (u32 j = 0; j < B.num_tris; ++j) {
            Vec3<double> p, q;
            double d2 = tri_tri_dist2(At, &bt[3 * static_cast<size_t>(j)], p, q);
            if (certify_above >= 0.0 && d2 > certify_above * certify_above) {
                const double lb = tri_gap_lower_bound(At, &bt[3 * static_cast<size_t>(j)], p, q);
                d2 = std::min(d2, lb * lb);
            }
            if (d2 < best) {
                best = d2;
                bp = p;
                bq = q;
                r.ta = i;
                r.tb = j;
            }
        }
    }
    r.tri_tests = 0;
    r.within = true;
    r.exact = true;
    r.dist = std::sqrt(best);
    r.lower = r.dist;
    const double pa[3] = {bp.x, bp.y, bp.z}, pb[3] = {bq.x, bq.y, bq.z};
    XA.apply(pa, r.pa);
    XA.apply(pb, r.pb);
    return r;
}

}  // namespace fc
