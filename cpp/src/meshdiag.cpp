// meshdiag.cpp: what an asset looks like as input data (MeshReport) and its oriented
// bounding box.  Both run once per asset, at load time.
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fabclash/geom.hpp"
#include "fabclash/mesh.hpp"

namespace fc {
namespace {

using V3 = Vec3<double>;

inline V3 vtx(const Mesh& M, u32 t, int k) {
    const double* p = M.tri.data() + 9 * static_cast<size_t>(t) + 3 * k;
    return V3(p[0], p[1], p[2]);
}

// Cyclic Jacobi for a symmetric 3x3 matrix; the columns of V are the eigenvectors.
void jacobi3(double A[3][3], double V[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) V[i][j] = i == j ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 32; ++sweep) {
        const double off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
        const double diag = std::fabs(A[0][0]) + std::fabs(A[1][1]) + std::fabs(A[2][2]);
        if (off <= 1e-15 * diag) break;
        for (int p = 0; p < 2; ++p)
            for (int q = p + 1; q < 3; ++q) {
                if (A[p][q] == 0.0) continue;
                const double theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < 3; ++k) {  // A <- A * J
                    const double akp = A[k][p], akq = A[k][q];
                    A[k][p] = c * akp - s * akq;
                    A[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 3; ++k) {  // A <- J^T * A
                    const double apk = A[p][k], aqk = A[q][k];
                    A[p][k] = c * apk - s * aqk;
                    A[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 3; ++k) {
                    const double vkp = V[k][p], vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
    }
}

// Does segment p-q pass through the interior of the triangle, with both end points
// clearly off its plane?  `tol` is a length; everything closer than that to the plane,
// or to the border of the triangle, counts as touching and not as crossing.
bool pierces(const V3& p, const V3& q, const V3* T, double tol) {
    const V3 e1 = T[1] - T[0], e2 = T[2] - T[0];
    const V3 n = cross(e1, e2);
    const double nn = dot(n, n);
    if (!(nn > 0.0)) return false;
    const double nl = std::sqrt(nn);
    const double sp = dot(p - T[0], n) / nl, sq = dot(q - T[0], n) / nl;
    if (!((sp > tol && sq < -tol) || (sp < -tol && sq > tol))) return false;
    const V3 x = p + (q - p) * (sp / (sp - sq));
    // barycentric coordinates of x, turned into distances from the three edges
    const V3 w = x - T[0];
    const double b1 = dot(cross(w, e2), n) / nn, b2 = dot(cross(e1, w), n) / nn, b0 = 1.0 - b1 - b2;
    const double h0 = nl / std::sqrt(dot(T[2] - T[1], T[2] - T[1]));  // heights of the triangle
    const double h1 = nl / std::sqrt(dot(e2, e2)), h2 = nl / std::sqrt(dot(e1, e1));
    return b0 * h0 > tol && b1 * h1 > tol && b2 * h2 > tol;
}

inline bool boxes_meet(const BvhNode& a, const BvhNode& b, double tol) {
    for (int k = 0; k < 3; ++k)
        if (a.lo[k] > b.hi[k] + tol || b.lo[k] > a.hi[k] + tol) return false;
    return true;
}

}  // namespace

void compute_obb(Mesh& M) {
    const size_t n = M.tri.size() / 3;
    for (int k = 0; k < 3; ++k) {
        M.obb_c[k] = 0.5 * (M.lo[k] + M.hi[k]);
        M.obb_h[k] = 0.5 * (M.hi[k] - M.lo[k]);
        for (int j = 0; j < 3; ++j) M.obb_ax[k][j] = k == j ? 1.0 : 0.0;
    }
    M.obb_tight = false;
    if (n == 0) return;

    double mean[3] = {0, 0, 0};
    for (size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) mean[k] += M.tri[3 * i + k];
    for (int k = 0; k < 3; ++k) mean[k] /= static_cast<double>(n);
    double C[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (size_t i = 0; i < n; ++i) {
        const double d[3] = {M.tri[3 * i] - mean[0], M.tri[3 * i + 1] - mean[1], M.tri[3 * i + 2] - mean[2]};
        for (int a = 0; a < 3; ++a)
            for (int b = a; b < 3; ++b) C[a][b] += d[a] * d[b];
    }
    C[1][0] = C[0][1];
    C[2][0] = C[0][2];
    C[2][1] = C[1][2];
    double V[3][3];
    jacobi3(C, V);

    // Orthonormal frame from the eigenvectors (Gram-Schmidt, then a cross product).
    V3 a0(V[0][0], V[1][0], V[2][0]), a1(V[0][1], V[1][1], V[2][1]);
    const double l0 = std::sqrt(dot(a0, a0));
    if (!(l0 > 0.0)) return;
    a0 = a0 * (1.0 / l0);
    a1 = a1 - a0 * dot(a1, a0);
    const double l1 = std::sqrt(dot(a1, a1));
    if (!(l1 > 1e-8)) return;
    a1 = a1 * (1.0 / l1);
    const V3 a2 = cross(a0, a1);
    const V3 ax[3] = {a0, a1, a2};

    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
        lo[k] = 1e300;
        hi[k] = -1e300;
    }
    for (size_t i = 0; i < n; ++i) {
        const V3 p(M.tri[3 * i] - mean[0], M.tri[3 * i + 1] - mean[1], M.tri[3 * i + 2] - mean[2]);
        for (int k = 0; k < 3; ++k) {
            const double s = dot(p, ax[k]);
            lo[k] = std::min(lo[k], s);
            hi[k] = std::max(hi[k], s);
        }
    }
    // Compare volumes with a floor on every extent, so that flat meshes compare sensibly.
    const double diag = std::sqrt((M.hi[0] - M.lo[0]) * (M.hi[0] - M.lo[0]) + (M.hi[1] - M.lo[1]) * (M.hi[1] - M.lo[1]) +
                                  (M.hi[2] - M.lo[2]) * (M.hi[2] - M.lo[2]));
    const double floor_ = 1e-6 * diag + 1e-300;
    double vol_box = 1.0, vol_pca = 1.0;
    for (int k = 0; k < 3; ++k) {
        vol_box *= (M.hi[k] - M.lo[k]) + floor_;
        vol_pca *= (hi[k] - lo[k]) + floor_;
    }
    if (!(vol_pca < 0.5 * vol_box)) return;

    M.obb_tight = true;
    for (int k = 0; k < 3; ++k) {
        M.obb_ax[k][0] = ax[k].x;
        M.obb_ax[k][1] = ax[k].y;
        M.obb_ax[k][2] = ax[k].z;
        M.obb_h[k] = 0.5 * (hi[k] - lo[k]);
    }
    for (int j = 0; j < 3; ++j) {
        double c = mean[j];
        for (int k = 0; k < 3; ++k) c += 0.5 * (lo[k] + hi[k]) * M.obb_ax[k][j];
        M.obb_c[j] = c;
    }
}

std::shared_ptr<Mesh> principal_frame_copy(const Mesh& M) {
    const size_t nt = M.num_tris;
    std::vector<double> verts(9 * nt);
    std::vector<u32> idx(3 * nt);
    for (size_t i = 0; i < nt; ++i) {
        const size_t t = M.tri_id[i];  // back to the original order, so triangle indices stay what they were
        for (int v = 0; v < 3; ++v) {
            const double* p = M.tri.data() + 9 * i + 3 * v;
            for (int k = 0; k < 3; ++k)
                verts[9 * t + 3 * v + k] = M.obb_ax[k][0] * p[0] + M.obb_ax[k][1] * p[1] + M.obb_ax[k][2] * p[2];
            idx[3 * t + v] = static_cast<u32>(3 * t + v);
        }
    }
    auto C = std::make_shared<Mesh>();
    C->build(verts.data(), 3 * nt, idx.data(), nt, M.max_leaf);
    return C;
}

MeshReport diagnose(const Mesh& M, bool self_test, u64 budget) {
    MeshReport r;
    r.triangles = M.num_tris;
    r.vertices = M.num_verts;
    r.components = static_cast<u32>(M.comp_rep.size());
    r.closed = M.closed;
    const size_t nt = M.num_tris;
    const double scale = M.max_abs + M.max_edge + 1e-300;
    const double tol = 1e-9 * scale;  // lengths below this are indistinguishable from zero here

    // Area, signed volume (about the bounding-sphere centre, for conditioning), degenerate faces.
    const V3 c(M.sphere_c[0], M.sphere_c[1], M.sphere_c[2]);
    double vol6 = 0.0, area2 = 0.0;
    for (size_t t = 0; t < nt; ++t) {
        const V3 a = vtx(M, static_cast<u32>(t), 0) - c, b = vtx(M, static_cast<u32>(t), 1) - c, d = vtx(M, static_cast<u32>(t), 2) - c;
        const V3 n = cross(b - a, d - a);
        const double nl = std::sqrt(dot(n, n));
        area2 += nl;
        vol6 += dot(a, cross(b, d));
        const double longest = std::sqrt(std::max(dot(b - a, b - a), std::max(dot(d - b, d - b), dot(a - d, a - d))));
        const u32* v = M.tri_v.data() + 3 * t;
        if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0] || !(nl > tol * longest)) ++r.degenerate;  // height below tol
    }
    r.area = 0.5 * area2;
    r.volume = vol6 / 6.0;
    r.inward = r.closed && r.volume < 0.0;

    // Edge use on the welded topology: (forward, backward) counts per undirected edge.
    {
        std::unordered_map<u64, std::pair<u32, u32>> edges;
        edges.reserve(nt * 2);
        for (size_t t = 0; t < nt; ++t) {
            const u32* v = M.tri_v.data() + 3 * t;
            if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0]) continue;
            for (int e = 0; e < 3; ++e) {
                const u32 a = v[e], b = v[(e + 1) % 3];
                if (a < b)
                    ++edges[(static_cast<u64>(a) << 32) | b].first;
                else
                    ++edges[(static_cast<u64>(b) << 32) | a].second;
            }
        }
        for (const auto& kv : edges) {
            const u32 f = kv.second.first, b = kv.second.second;
            if (f + b == 1)
                ++r.open_edges;
            else if (f + b > 2)
                ++r.nonmanifold_edges;
            else if (f != b)
                ++r.misoriented_edges;
        }
    }
    if (!self_test || nt < 2) {
        r.self_checked = self_test;
        return r;
    }

    // Self-intersection: the tree against itself.  Triangle pairs that share a welded
    // vertex are neighbours on the surface and are not examined.
    u64 tests = 0;
    bool complete = true;
    auto test_tris = [&](u32 i, u32 j) {
        const u32* vi = M.tri_v.data() + 3 * static_cast<size_t>(i);
        const u32* vj = M.tri_v.data() + 3 * static_cast<size_t>(j);
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                if (vi[a] == vj[b]) return;
        ++tests;
        const V3 A[3] = {vtx(M, i, 0), vtx(M, i, 1), vtx(M, i, 2)};
        const V3 B[3] = {vtx(M, j, 0), vtx(M, j, 1), vtx(M, j, 2)};
        for (int k = 0; k < 3; ++k)
            if (std::max(A[0][k], std::max(A[1][k], A[2][k])) + tol < std::min(B[0][k], std::min(B[1][k], B[2][k])) ||
                std::max(B[0][k], std::max(B[1][k], B[2][k])) + tol < std::min(A[0][k], std::min(A[1][k], A[2][k])))
                return;
        bool cross_ = false;
        for (int e = 0; e < 3 && !cross_; ++e)
            cross_ = pierces(A[e], A[(e + 1) % 3], B, tol) || pierces(B[e], B[(e + 1) % 3], A, tol);
        if (cross_) {
            if (r.self_crossings++ == 0) {
                r.first_a = M.tri_id[i];
                r.first_b = M.tri_id[j];
            }
            return;
        }
        V3 pa, pb;
        if (tri_tri_dist2(A, B, pa, pb) <= tol * tol) ++r.self_contacts;
    };
    std::vector<std::pair<u32, u32>> stack;
    stack.emplace_back(0u, 0u);
    while (!stack.empty()) {
        if (tests > budget) {
            complete = false;
            break;
        }
        const auto [ia, ib] = stack.back();
        stack.pop_back();
        const BvhNode& a = M.nodes[ia];
        const BvhNode& b = M.nodes[ib];
        if (ia == ib) {
            if (a.count > 0) {
                for (u32 i = 0; i < a.count; ++i)
                    for (u32 j = i + 1; j < a.count; ++j) test_tris(a.left + i, a.left + j);
            } else {
                stack.emplace_back(a.left, a.left);
                stack.emplace_back(a.left + 1, a.left + 1);
                stack.emplace_back(a.left, a.left + 1);
            }
            continue;
        }
        if (!boxes_meet(a, b, tol)) continue;
        if (a.count > 0 && b.count > 0) {
            for (u32 i = 0; i < a.count; ++i)
                for (u32 j = 0; j < b.count; ++j) test_tris(a.left + i, b.left + j);
        } else if (b.count > 0 || (a.count == 0 && ia < ib)) {
            stack.emplace_back(a.left, ib);
            stack.emplace_back(a.left + 1, ib);
        } else {
            stack.emplace_back(ia, b.left);
            stack.emplace_back(ia, b.left + 1);
        }
    }
    r.self_checked = complete;
    return r;
}

}  // namespace fc
