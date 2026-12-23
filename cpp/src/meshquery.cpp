#include "fabclash/meshquery.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>

namespace fc {
namespace {

using V3 = Vec3<double>;

// Fallback ray directions: generic (no component near zero, no simple ratios), so a
// ray virtually never runs along an axis-aligned face or through a lattice of vertices.
const double kDiag[2][3] = {
    {0.61237243569579447, 0.33071891388307384, 0.71807033081725358},
    {-0.70224688317678870, -0.38268343236508978, 0.60048415954180330},
};
// Small generic tilts applied to the six axis directions (see mesh_winding).
const double kTilt[6][2] = {
    {0.0213, 0.0137}, {-0.0171, 0.0259}, {0.0191, -0.0233}, {-0.0127, -0.0281}, {0.0241, 0.0109}, {-0.0153, 0.0197},
};

inline V3 normalized(const V3& v) {
    const double l = std::sqrt(len2(v));
    return l > 0 ? v * (1.0 / l) : v;
}

// Signed crossing count along one ray; false if the result cannot be trusted.
bool ray_winding(const Mesh& M, const double o_[3], const double d_[3], int& w) {
    const V3 o(o_[0], o_[1], o_[2]);
    const V3 d = normalized(V3(d_[0], d_[1], d_[2]));
    const double inv[3] = {1.0 / d.x, 1.0 / d.y, 1.0 / d.z};
    const double scale = 1.0 + M.max_abs + std::fabs(o.x) + std::fabs(o.y) + std::fabs(o.z);
    const double amb = 1e-9;            // barycentric band treated as "on an edge"
    const double tamb = 1e-10 * scale;  // |t| below this: the ray starts on the surface
    const double slab = 1e-12 * scale;
    w = 0;
    thread_local std::vector<u32> stack;
    stack.clear();
    stack.push_back(0);
    while (!stack.empty()) {
        const BvhNode& n = M.nodes[stack.back()];
        stack.pop_back();
        double t0 = 0.0, t1 = std::numeric_limits<double>::infinity();
        for (int k = 0; k < 3; ++k) {
            double a = (static_cast<double>(n.lo[k]) - o[k]) * inv[k];
            double b = (static_cast<double>(n.hi[k]) - o[k]) * inv[k];
            if (a > b) std::swap(a, b);
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
        }
        if (t0 > t1 + slab) continue;
        if (n.count == 0) {
            stack.push_back(n.left);
            stack.push_back(n.left + 1);
            continue;
        }
        for (u32 i = 0; i < n.count; ++i) {
            V3 T[3];
            load_tri(M.tri.data() + 9 * static_cast<size_t>(n.left + i), T);
            const V3 e1 = T[1] - T[0], e2 = T[2] - T[0];
            const V3 nrm = cross(e1, e2);
            const double nn = std::sqrt(len2(nrm));
            if (!(nn > 0.0)) continue;  // zero-area triangle carries no surface
            const V3 h = cross(d, e2);
            const double det = dot(e1, h);  // = -d . nrm
            const V3 s = o - T[0];
            if (std::fabs(det) <= 1e-11 * nn) {
                // Ray (nearly) parallel to the triangle's plane: harmless unless it runs in the plane.
                if (std::fabs(dot(nrm, s)) <= tamb * nn) return false;
                continue;
            }
            const double f = 1.0 / det;
            const double u = f * dot(s, h);
            const V3 q = cross(s, e1);
            const double v = f * dot(d, q);
            const double t = f * dot(e2, q);
            if (u < -amb || v < -amb || u + v > 1.0 + amb) continue;  // clearly misses
            if (t < -tamb) continue;                                  // clearly behind the origin
            if (u < amb || v < amb || u + v > 1.0 - amb || t < tamb) return false;  // edge / vertex / on-surface
            w += det < 0.0 ? 1 : -1;  // det < 0  <=>  d . n > 0  <=>  leaving an outward-oriented solid
        }
    }
    return true;
}

inline double box_point_d2(const BvhNode& n, const V3& p) {
    double d2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double lo = n.lo[k], hi = n.hi[k];
        const double g = p[k] < lo ? lo - p[k] : (p[k] > hi ? p[k] - hi : 0.0);
        d2 += g * g;
    }
    return d2;
}

inline void xf_point(const RelXf<double>& X, const double* p, double* out) {
    for (int i = 0; i < 3; ++i) out[i] = X.R[i][0] * p[0] + X.R[i][1] * p[1] + X.R[i][2] * p[2] + X.t[i];
}

// Where a point stands relative to the solid O, with a tolerance band around its surface.
enum PointState { kOut = 0, kBand = 1, kDeep = 2 };
PointState point_state(const Mesh& O, const double x[3], double eps) {
    for (int k = 0; k < 3; ++k)
        if (x[k] < O.lo[k] - eps || x[k] > O.hi[k] + eps) return kOut;
    if (mesh_any_within(O, x, eps)) return kBand;
    const int w = mesh_winding(O, x);
    if (w == kWindingUnknown) return kBand;  // cannot tell: keep walking, certify nothing
    return w != 0 ? kDeep : kOut;
}

// Enumerate triangle pairs of (A, B) closer than r.  f(ia, ib, TA, TB) with both
// triangles in A's frame; it returns false to stop early.
template <class F>
void for_each_close_pair(const Mesh& A, const Mesh& B, const RelXf<double>& X, double r, double slack, F&& f) {
    const double thr = (r + slack) * (r + slack);
    const double r2 = r * r;
    thread_local std::vector<std::pair<u32, u32>> stack;
    stack.clear();
    if (node_pair_lb2(A.nodes[0], B.nodes[0], X) > thr) return;
    stack.emplace_back(0u, 0u);
    while (!stack.empty()) {
        const auto e = stack.back();
        stack.pop_back();
        const BvhNode& na = A.nodes[e.first];
        const BvhNode& nb = B.nodes[e.second];
        if (na.count != 0 && nb.count != 0) {
            for (u32 ib = 0; ib < nb.count; ++ib) {
                V3 TB[3];
                load_tri_xf(B.tri.data() + 9 * static_cast<size_t>(nb.left + ib), X, TB);
                for (u32 ia = 0; ia < na.count; ++ia) {
                    V3 TA[3], p, q;
                    load_tri(A.tri.data() + 9 * static_cast<size_t>(na.left + ia), TA);
                    if (tri_tri_dist2(TA, TB, p, q) <= r2) {
                        if (!f(na.left + ia, nb.left + ib, TA, TB)) return;
                    }
                }
            }
            continue;
        }
        const bool splitA = nb.count != 0 || (na.count == 0 && node_diag2<double>(na) >= node_diag2<double>(nb));
        for (u32 c = 0; c < 2; ++c) {
            const u32 a = splitA ? na.left + c : e.first;
            const u32 b = splitA ? e.second : nb.left + c;
            if (node_pair_lb2(A.nodes[a], B.nodes[b], X) <= thr) stack.emplace_back(a, b);
        }
    }
}

// Segment along which two triangles meet (both in one frame; nA, nB unit normals).
// False if they are (nearly) coplanar or do not share a point on the common line.
bool isect_segment(const V3* A, const V3* B, const V3& nA, const V3& nB, double tol, V3& x0, V3& x1) {
    const V3 L = cross(nA, nB);  // direction of the line common to both planes
    const double l2 = len2(L);
    if (l2 < 1e-12) return false;
    auto span = [&](const V3* T, const V3& nOther, const V3& pOther, double& lo, double& hi, V3& plo, V3& phi) {
        double s[3];
        for (int i = 0; i < 3; ++i) s[i] = dot(nOther, T[i] - pOther);
        bool any = false;
        lo = std::numeric_limits<double>::infinity();
        hi = -lo;
        auto add = [&](const V3& x) {
            const double t = dot(L, x);
            if (t < lo) {
                lo = t;
                plo = x;
            }
            if (t > hi) {
                hi = t;
                phi = x;
            }
            any = true;
        };
        for (int i = 0; i < 3; ++i) {
            const int j = i == 2 ? 0 : i + 1;
            if (std::fabs(s[i]) <= tol) add(T[i]);
            if ((s[i] > tol && s[j] < -tol) || (s[i] < -tol && s[j] > tol)) add(T[i] + (T[j] - T[i]) * (s[i] / (s[i] - s[j])));
        }
        return any;
    };
    double alo, ahi, blo, bhi;
    V3 pal, pah, pbl, pbh;
    if (!span(A, nB, B[0], alo, ahi, pal, pah)) return false;
    if (!span(B, nA, A[0], blo, bhi, pbl, pbh)) return false;
    const double lo = std::max(alo, blo), hi = std::min(ahi, bhi);
    if (hi < lo - tol * std::sqrt(l2)) return false;
    x0 = alo >= blo ? pal : pbl;
    x1 = ahi <= bhi ? pah : pbh;
    return true;
}

// Walk across the surface of S, starting from the given triangles and from one vertex
// per component, through every vertex that is inside the solid O or within eps of its
// surface.  Returns true as soon as a vertex or a triangle centroid is certified to be
// inside O deeper than eps.  The walk stops at vertices that are outside, so its cost
// is proportional to the part of S that is in contact with or inside O, not to the
// size of either mesh.
bool walk_inside(const Mesh& S, const Mesh& O, const RelXf<double>& toO, const std::vector<u32>& start_tris, double eps,
                 u32& nprobes) {
    thread_local std::vector<u32> vstamp, tstamp, queue;
    thread_local u32 gen = 0;
    if (++gen == 0) {
        std::fill(vstamp.begin(), vstamp.end(), 0u);
        std::fill(tstamp.begin(), tstamp.end(), 0u);
        gen = 1;
    }
    if (vstamp.size() < S.num_verts) vstamp.resize(S.num_verts, 0u);
    if (tstamp.size() < S.num_tris) tstamp.resize(S.num_tris, 0u);
    queue.clear();

    auto visit_tri = [&](u32 t) {  // true = certified deep
        if (tstamp[t] == gen) return false;
        tstamp[t] = gen;
        const double* v = S.tri.data() + 9 * static_cast<size_t>(t);
        const double c[3] = {(v[0] + v[3] + v[6]) / 3.0, (v[1] + v[4] + v[7]) / 3.0, (v[2] + v[5] + v[8]) / 3.0};
        double co[3];
        xf_point(toO, c, co);
        ++nprobes;
        if (point_state(O, co, eps) == kDeep) return true;
        for (int k = 0; k < 3; ++k) {
            const u32 vid = S.tri_v[3 * static_cast<size_t>(t) + k];
            if (vstamp[vid] != gen) {
                vstamp[vid] = gen;
                queue.push_back(vid);
            }
        }
        return false;
    };

    for (const u32 t : start_tris)
        if (visit_tri(t)) return true;
    for (const u32 v : S.comp_rep)
        if (vstamp[v] != gen) {
            vstamp[v] = gen;
            queue.push_back(v);
        }
    for (size_t head = 0; head < queue.size(); ++head) {
        const u32 v = queue[head];
        double xo[3];
        xf_point(toO, S.vpos.data() + 3 * static_cast<size_t>(v), xo);
        ++nprobes;
        const PointState st = point_state(O, xo, eps);
        if (st == kDeep) return true;
        if (st == kOut) continue;
        for (u32 k = S.v_off[v]; k < S.v_off[v + 1]; ++k)
            if (visit_tri(S.v_tri[k])) return true;
    }
    return false;
}

}  // namespace

int mesh_winding(const Mesh& M, const double p[3]) {
    // Candidate rays: the six axis directions ordered by how soon they leave the
    // bounding box (a short ray crosses few BVH nodes; for a floor-wide pipe network
    // that is the vertical one), each tilted slightly so it is generic, then two
    // diagonals as a fallback.
    struct Cand {
        double exit;
        int axis;
        double sign;
    };
    Cand c[6];
    for (int k = 0; k < 3; ++k) {
        c[2 * k] = Cand{M.hi[k] - p[k], k, 1.0};
        c[2 * k + 1] = Cand{p[k] - M.lo[k], k, -1.0};
        if (c[2 * k].exit < 0.0 || c[2 * k + 1].exit < 0.0) return 0;  // outside the bounding box
    }
    for (int i = 1; i < 6; ++i)
        for (int j = i; j > 0 && c[j].exit < c[j - 1].exit; --j) std::swap(c[j], c[j - 1]);
    int vals[8];
    int nvals = 0;
    for (int i = 0; i < 8; ++i) {
        double d[3];
        if (i < 6) {
            const int idx = 2 * c[i].axis + (c[i].sign < 0.0 ? 1 : 0);
            d[c[i].axis] = c[i].sign;
            d[(c[i].axis + 1) % 3] = kTilt[idx][0];
            d[(c[i].axis + 2) % 3] = kTilt[idx][1];
        } else {
            for (int k = 0; k < 3; ++k) d[k] = kDiag[i - 6][k];
        }
        int w = 0;
        if (!ray_winding(M, p, d, w)) continue;
        for (int j = 0; j < nvals; ++j)
            if (vals[j] == w) return w;
        vals[nvals++] = w;
    }
    return kWindingUnknown;
}

bool mesh_any_within(const Mesh& M, const double p_[3], double r) {
    const V3 p(p_[0], p_[1], p_[2]);
    const double r2 = r * r;
    thread_local std::vector<u32> stack;
    stack.clear();
    stack.push_back(0);
    while (!stack.empty()) {
        const BvhNode& n = M.nodes[stack.back()];
        stack.pop_back();
        if (box_point_d2(n, p) > r2) continue;
        if (n.count == 0) {
            stack.push_back(n.left);
            stack.push_back(n.left + 1);
            continue;
        }
        for (u32 i = 0; i < n.count; ++i) {
            V3 T[3];
            load_tri(M.tri.data() + 9 * static_cast<size_t>(n.left + i), T);
            if (len2(p - closest_on_triangle(p, T[0], T[1], T[2])) <= r2) return true;
        }
    }
    return false;
}

double mesh_point_dist2(const Mesh& M, const double p_[3], double upper2) {
    const V3 p(p_[0], p_[1], p_[2]);
    double best = upper2;
    thread_local std::vector<u32> stack;
    stack.clear();
    stack.push_back(0);
    while (!stack.empty()) {
        const BvhNode& n = M.nodes[stack.back()];
        stack.pop_back();
        if (box_point_d2(n, p) >= best) continue;
        if (n.count == 0) {
            const double d0 = box_point_d2(M.nodes[n.left], p), d1 = box_point_d2(M.nodes[n.left + 1], p);
            if (d0 < d1) {  // nearer child on top of the stack
                stack.push_back(n.left + 1);
                stack.push_back(n.left);
            } else {
                stack.push_back(n.left);
                stack.push_back(n.left + 1);
            }
            continue;
        }
        for (u32 i = 0; i < n.count; ++i) {
            V3 T[3];
            load_tri(M.tri.data() + 9 * static_cast<size_t>(n.left + i), T);
            best = std::min(best, len2(p - closest_on_triangle(p, T[0], T[1], T[2])));
        }
    }
    return best;
}

bool mesh_deeper_than(const Mesh& M, const double p[3], double depth) {
    for (int k = 0; k < 3; ++k)
        if (p[k] < M.lo[k] + depth || p[k] > M.hi[k] - depth) return false;  // cannot be that deep
    if (mesh_any_within(M, p, depth)) return false;  // too close to the surface (cheap, and makes the ray test safe)
    const int w = mesh_winding(M, p);
    return w != kWindingUnknown && w != 0;
}

void compute_interior_points(Mesh& M, int max_points) {
    M.interior.clear();
    if (!M.closed || max_points <= 0) return;
    const double ext = std::min(M.hi[0] - M.lo[0], std::min(M.hi[1] - M.lo[1], M.hi[2] - M.lo[2]));
    const double diag = std::sqrt((M.hi[0] - M.lo[0]) * (M.hi[0] - M.lo[0]) + (M.hi[1] - M.lo[1]) * (M.hi[1] - M.lo[1]) +
                                  (M.hi[2] - M.lo[2]) * (M.hi[2] - M.lo[2]));
    if (!(diag > 0.0)) return;
    struct Cand {
        double p[3];
        double depth;
    };
    std::vector<Cand> cands;
    auto consider = [&](const V3& x) {
        const double p[3] = {x.x, x.y, x.z};
        for (int k = 0; k < 3; ++k)
            if (p[k] <= M.lo[k] || p[k] >= M.hi[k]) return;
        const double d = std::sqrt(mesh_point_dist2(M, p, std::numeric_limits<double>::max()));
        if (!(d > 1e-9 * diag)) return;
        const int w = mesh_winding(M, p);
        if (w == kWindingUnknown || w == 0) return;
        cands.push_back(Cand{{p[0], p[1], p[2]}, d});
    };
    consider(V3(0.5 * (M.lo[0] + M.hi[0]), 0.5 * (M.lo[1] + M.hi[1]), 0.5 * (M.lo[2] + M.hi[2])));
    // Step off a spread of triangles along their normals (both ways, so the result does
    // not depend on the orientation convention), at several depths.
    const u32 n = M.num_tris;
    const u32 take = std::min<u32>(n, 48);
    const double base = ext > 1e-6 * diag ? ext : diag;
    for (u32 s = 0; s < take; ++s) {
        const u32 t = static_cast<u32>((static_cast<u64>(s) * n) / take);
        V3 T[3];
        load_tri(M.tri.data() + 9 * static_cast<size_t>(t), T);
        const V3 nrm = normalized(cross(T[1] - T[0], T[2] - T[0]));
        if (!(len2(nrm) > 0.5)) continue;
        const V3 c = (T[0] + T[1] + T[2]) * (1.0 / 3.0);
        for (const double f : {0.02, 0.1, 0.3, 0.5}) {
            consider(c - nrm * (f * base));
            consider(c + nrm * (f * base));
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.depth > b.depth; });
    // Keep the deepest ones, but spread out: skip candidates next to one already kept.
    for (const Cand& c : cands) {
        if (static_cast<int>(M.interior.size() / 4) >= max_points) break;
        bool close = false;
        for (size_t i = 0; i < M.interior.size(); i += 4) {
            const double dx = M.interior[i] - c.p[0], dy = M.interior[i + 1] - c.p[1], dz = M.interior[i + 2] - c.p[2];
            if (dx * dx + dy * dy + dz * dz < 0.01 * diag * diag) close = true;
        }
        if (close) continue;
        M.interior.insert(M.interior.end(), {c.p[0], c.p[1], c.p[2], c.depth});
    }
}

bool penetration_exceeds(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double eps_touch, double eps_depth,
                         PenetrationStats* st) {
    const RelXf<double> Xab = make_rel<double>(XA, XB);  // B-local -> A-local
    const RelXf<double> Xba = make_rel<double>(XB, XA);  // A-local -> B-local
    const double slack = 64.0 * DBL_EPSILON * (A.max_abs + B.max_abs + std::fabs(Xab.t[0]) + std::fabs(Xab.t[1]) + std::fabs(Xab.t[2]));
    u32 npairs = 0, nprobes = 0;
    bool hard = false;
    auto done = [&]() {
        if (st) {
            st->touching_pairs = npairs;
            st->probes = nprobes;
        }
        return hard;
    };
    // Points below are in A's frame.
    auto deep_in_B = [&](const V3& x) {
        const double xa[3] = {x.x, x.y, x.z};
        double xb[3];
        xf_point(Xba, xa, xb);
        ++nprobes;
        return mesh_deeper_than(B, xb, eps_depth);
    };
    auto deep_in_A = [&](const V3& x) {
        const double xa[3] = {x.x, x.y, x.z};
        ++nprobes;
        return mesh_deeper_than(A, xa, eps_depth);
    };

    // (0) A proof, in constant time, that nothing can be deep.  Every certificate below
    // is a point of one object lying inside the other solid with no surface within
    // eps_depth; such a point lies in the first object's bounding box and at least
    // eps_depth inside the second one's.  If along a box axis one object ends within
    // eps_depth of where the other begins, no such point exists in either direction.
    // Both local frames are tried (six axes).  This settles the bulk of all contacts in
    // a plant: whatever stands on a floor, hangs from a slab or abuts a neighbour.
    // (Not for two open surfaces: their criterion (2c) is not a point certificate.)
    if (A.closed || B.closed) {
        auto ends_where_other_begins = [&](const Mesh& P, const Mesh& Q, const RelXf<double>& toP) {
            for (int i = 0; i < 3; ++i) {
                double c = toP.t[i], r = slack;  // enclosure of Q's box along axis i of P's frame
                for (int j = 0; j < 3; ++j) {
                    c += toP.R[i][j] * (0.5 * (Q.lo[j] + Q.hi[j]));
                    r += std::fabs(toP.R[i][j]) * (0.5 * (Q.hi[j] - Q.lo[j]));
                }
                r += 4.0 * DBL_EPSILON * (std::fabs(c) + r);
                if (c - r >= P.hi[i] - eps_depth || P.lo[i] >= c + r - eps_depth) return true;
            }
            return false;
        };
        if (ends_where_other_begins(A, B, Xab) || ends_where_other_begins(B, A, Xba)) return done();
    }

    // (1) Interior points.  A point deep inside one solid that is also deep inside the
    // other proves a thick overlap.  It is the only test that sees two coincident
    // copies of an object (all their surface points lie exactly on each other), and it
    // answers before any triangle pair has been enumerated.
    if (A.closed && B.closed) {
        for (size_t i = 0; i + 3 < A.interior.size() && !hard; i += 4)
            if (A.interior[i + 3] > eps_depth) hard = deep_in_B(V3(A.interior[i], A.interior[i + 1], A.interior[i + 2]));
        for (size_t i = 0; i + 3 < B.interior.size() && !hard; i += 4)
            if (B.interior[i + 3] > eps_depth) {
                double xa[3];
                xf_point(Xab, B.interior.data() + i, xa);
                hard = deep_in_A(V3(xa[0], xa[1], xa[2]));
            }
        if (hard) return done();
    }

    // (2) The triangle pairs in contact, and probes next to each of them.
    thread_local std::vector<u32> startA, startB;
    startA.clear();
    startB.clear();
    for_each_close_pair(A, B, Xab, eps_touch, slack, [&](u32 ia, u32 ib, const V3* TA, const V3* TB) {
        ++npairs;
        startA.push_back(ia);
        startB.push_back(ib);
        const V3 nAr = cross(TA[1] - TA[0], TA[2] - TA[0]);
        const V3 nBr = cross(TB[1] - TB[0], TB[2] - TB[0]);
        const double la = std::sqrt(len2(nAr)), lb = std::sqrt(len2(nBr));
        if (!(la > 0.0) || !(lb > 0.0)) return true;  // a degenerate triangle has no face to probe from
        const V3 nA = nAr * (1.0 / la), nB = nBr * (1.0 / lb);
        const double c = dot(nA, nB);
        const double sin2 = 1.0 - c * c;
        if (!(sin2 > 1e-8)) return true;  // (anti)parallel faces: coplanar contact proves nothing
        const double sn = std::sqrt(sin2);

        // (2a) Where the two faces cross: step off the middle of the intersection
        // segment, along one face and perpendicular to the segment, to the point that
        // lies 2*eps_depth behind (or in front of) the other face.  Both sides are
        // tried, so nothing depends on the orientation convention of the meshes.  This
        // resolves large flat triangles whose vertices are all far from the overlap
        // (a duct through a wall).
        V3 x0, x1;
        const bool crossing = isect_segment(TA, TB, nA, nB, eps_touch, x0, x1);
        if (crossing) {
            const V3 m = (x0 + x1) * 0.5;
            const double step = 2.0 * eps_depth / sn;
            if (B.closed) {
                const V3 g = (nB - nA * c) * (1.0 / sn);  // in A's plane, perpendicular to the intersection line
                for (const double sgn : {1.0, -1.0}) {
                    const V3 x = m + g * (sgn * step);
                    if (point_in_tri(x, TA, nAr) && deep_in_B(x)) return !(hard = true);
                }
            }
            if (A.closed) {
                const V3 g = (nA - nB * c) * (1.0 / sn);
                for (const double sgn : {1.0, -1.0}) {
                    const V3 x = m + g * (sgn * step);
                    if (point_in_tri(x, TB, nBr) && deep_in_A(x)) return !(hard = true);
                }
            }
        }

        // (2b) Where an edge of one triangle pierces the other: step along the edge to
        // 1.5*eps_depth beyond the pierced face.  This is what sees two edges cutting
        // into each other, where the deepest point lies in the middle of an edge and
        // no vertex is inside.
        auto edge_probes = [&](const V3* Ts, const V3* To, const V3& no, const V3& nor, bool other_is_B) {
            for (int i = 0; i < 3; ++i) {
                const int j = i == 2 ? 0 : i + 1;
                const double sa = dot(no, Ts[i] - To[0]), sb = dot(no, Ts[j] - To[0]);
                if (!((sa > eps_touch && sb < -eps_touch) || (sa < -eps_touch && sb > eps_touch))) continue;
                const V3 e = Ts[j] - Ts[i];
                const double tp = sa / (sa - sb);
                if (!point_in_tri(Ts[i] + e * tp, To, nor)) continue;
                const double dt = 1.5 * eps_depth / std::fabs(sa - sb);
                for (const double sgn : {1.0, -1.0}) {
                    const double t2 = tp + sgn * dt;
                    if (t2 < 0.0 || t2 > 1.0) continue;
                    const V3 y = Ts[i] + e * t2;
                    if (other_is_B ? deep_in_B(y) : deep_in_A(y)) return true;
                }
            }
            return false;
        };
        if (B.closed && edge_probes(TA, TB, nB, nBr, true)) return !(hard = true);
        if (A.closed && edge_probes(TB, TA, nA, nAr, false)) return !(hard = true);

        // (2c) Two open surfaces have no inside, so the solid tests above do not apply.
        // They are treated as thin sheets: crossing each other by more than eps_depth
        // on both sides is a hard clash, lying against each other is contact.
        if (!A.closed && !B.closed && crossing) {
            auto straddles = [&](const V3* T, const V3& n, const V3& p0) {
                double lo = 0.0, hi = 0.0;
                for (int i = 0; i < 3; ++i) {
                    const double s = dot(n, T[i] - p0);
                    lo = std::min(lo, s);
                    hi = std::max(hi, s);
                }
                return lo < -eps_depth && hi > eps_depth;
            };
            if (straddles(TA, nB, TB[0]) && straddles(TB, nA, TA[0]) && len2(x1 - x0) > eps_depth * eps_depth) return !(hard = true);
        }
        return true;
    });
    if (hard) return done();

    // (3) Walk into each solid from the contact region (see walk_inside).
    if (B.closed) hard = walk_inside(A, B, Xba, startA, eps_depth, nprobes);
    if (!hard && A.closed) hard = walk_inside(B, A, Xab, startB, eps_depth, nprobes);
    return done();
}

int contains_component(const Mesh& outer, const Xform& Xo, const Mesh& inner, const Xform& Xi) {
    if (!outer.closed) return 0;
    const RelXf<double> X = make_rel<double>(Xo, Xi);  // inner-local -> outer-local
    bool unknown = false;
    for (const u32 v : inner.comp_rep) {
        double p[3];
        xf_point(X, inner.vpos.data() + 3 * static_cast<size_t>(v), p);
        bool in_box = true;
        for (int i = 0; i < 3; ++i)
            if (p[i] < outer.lo[i] || p[i] > outer.hi[i]) in_box = false;
        if (!in_box) continue;
        const int w = mesh_winding(outer, p);
        if (w == kWindingUnknown)
            unknown = true;
        else if (w != 0)
            return 1;
    }
    return unknown ? -1 : 0;
}

}  // namespace fc
