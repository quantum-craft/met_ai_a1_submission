// mesh.hpp: an immutable geometry asset (triangles + its bottom-level BVH) and
// host-side helpers for querying a pair of placed meshes.
#pragma once

#include <memory>
#include <vector>

#include "pairquery.hpp"

namespace fc {

struct Box3d {
    double lo[3];
    double hi[3];
};

// Binned-SAH top-down build over arbitrary boxes.  `order` receives the primitive
// permutation (leaf order).  Used for triangle BVHs (BLAS).
void build_bvh(const Box3d* boxes, u32 n, int max_leaf, std::vector<BvhNode>& nodes, std::vector<u32>& order, int& depth);

// Rigid placement of an asset in the world: x_world = R * x_local + t.
struct Xform {
    double R[3][3];
    double t[3];

    static Xform identity();
    // Row-major 4x4.  Throws unless it is a rigid placement: finite entries, a last row of
    // (0, 0, 0, 1), an upper-left 3x3 that is a rotation (orthonormal to 1e-6 and not a
    // reflection; it is then re-orthonormalised) and a translation within kMaxCoordinate.
    static Xform from_matrix4(const double* m);
    // Finite and within range: what a Scene requires of a placement, however it was built.
    bool usable() const;
    void apply(const double* p, double* out) const;
};

// Objects farther than this from the origin are refused.  A NaN or an infinite coordinate
// would not fail later on: it would silently take the object out of every box test, that
// is, out of the check.  And far beyond this distance a double no longer resolves the
// tolerances the engine works with (at 1e9 m neighbouring doubles are 1.2e-7 m apart).
constexpr double kMaxCoordinate = 1e9;

// B-local -> A-local, computed in double and then narrowed to T.
template <class T>
RelXf<T> make_rel(const Xform& A, const Xform& B) {
    RelXf<T> X;
    const double d[3] = {B.t[0] - A.t[0], B.t[1] - A.t[1], B.t[2] - A.t[2]};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double r = A.R[0][i] * B.R[0][j] + A.R[1][i] * B.R[1][j] + A.R[2][i] * B.R[2][j];
            X.R[i][j] = static_cast<T>(r);
            X.aR[i][j] = static_cast<T>(r < 0 ? -r : r);
        }
        X.t[i] = static_cast<T>(A.R[0][i] * d[0] + A.R[1][i] * d[1] + A.R[2][i] * d[2]);
    }
    return X;
}

struct Mesh {
    std::vector<BvhNode> nodes;
    std::vector<double> tri;   // 9 doubles per triangle, BVH leaf order
    std::vector<float> trif;   // float copy for float kernels / GPU upload (built by ensure_float)
    std::vector<BvhNodeF> nodesf;  // float copy of the tree, boxes rounded outward (ensure_float)
    std::vector<u32> tri_id;   // BVH order -> original triangle index
    double lo[3] = {0, 0, 0};  // exact local bounds
    double hi[3] = {0, 0, 0};
    double sphere_c[3] = {0, 0, 0};
    double sphere_r = 0;
    double max_abs = 0;  // largest |coordinate|, for rounding-error slack
    double max_edge = 0;  // longest triangle edge (bounds the near-parallel-edge error)
    int depth = 0;
    // The surface is a closed, consistently oriented 2-cycle: every edge is used as
    // often in one direction as in the other.  This is what makes "inside" well
    // defined (winding number), and it tolerates several solids sharing edges.
    bool closed = false;
    u32 num_tris = 0;
    u32 num_verts = 0;  // after welding

    // Welded topology: vertices with identical coordinates are one vertex.  Used to
    // walk across the surface when a contact has to be classified.
    std::vector<double> vpos;  // 3 doubles per welded vertex
    std::vector<u32> tri_v;    // 3 welded-vertex ids per triangle, BVH leaf order
    std::vector<u32> v_off;    // triangles around vertex v: v_tri[v_off[v] .. v_off[v+1])
    std::vector<u32> v_tri;
    // One welded vertex per connected component.  An object made of several disjoint
    // solids can have one of them swallowed by another object without any surface
    // contact, so containment must be tested per component.
    std::vector<u32> comp_rep;
    // A few points deep inside the solid (x, y, z, depth), closed meshes only.  Two
    // coincident copies of an object overlap completely, yet every surface sample of
    // one lies exactly on the surface of the other; interior points settle that case.
    std::vector<double> interior;

    // Oriented box enclosing the mesh, in local coordinates: centre, three orthonormal
    // axes (rows) and half extents.  It is the principal-axis box when that is clearly
    // smaller than the local bounds (a pipe modelled along a diagonal), otherwise the
    // local bounds themselves.  The broad phase uses it for a separating-axis distance
    // bound, which removes the diagonal and the rotated objects an AABB cannot separate.
    double obb_c[3] = {0, 0, 0};
    double obb_ax[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double obb_h[3] = {0, 0, 0};
    bool obb_tight = false;  // the principal-axis box was chosen
    int max_leaf = 4;        // leaf size the tree was built with

    void build(const double* verts, size_t nv, const u32* tris, size_t nt, int max_leaf = 4);
    void ensure_float();
    MeshViewT<double> view() const { return MeshViewT<double>{nodes.data(), tri.data()}; }
    MeshViewT<float> viewf() const { return MeshViewT<float>{nodesf.data(), trif.data()}; }
};

// What the engine found when it looked at an asset as input data.  Nothing here is
// refused: the report says which of the engine's assumptions hold for the asset.
//   closed == false          -> no inside/outside: contacts cannot be told from
//                               penetrations and containment is not tested
//   degenerate, misoriented  -> usually an export problem; harmless for distances
//   inward                   -> the solid is inside out; verdicts do not depend on it
//   self_crossings           -> parts of the asset pass through each other (a union of
//                               overlapping solids, or a modelling error); inside/outside
//                               stays defined by the winding number
//   self_contacts            -> parts that touch without sharing vertices (stacked blocks)
struct MeshReport {
    u32 triangles = 0, vertices = 0, components = 0;
    u32 degenerate = 0;         // triangles with no area
    u32 open_edges = 0;         // edges used by exactly one triangle
    u32 nonmanifold_edges = 0;  // edges used by more than two triangles
    u32 misoriented_edges = 0;  // edges whose two triangles run the same way round
    bool closed = false;
    bool inward = false;  // closed, but the signed volume is negative
    double volume = 0;    // signed volume (meaningful for closed meshes)
    double area = 0;
    bool self_checked = false;  // the two counts below are complete
    u64 self_crossings = 0;     // triangle pairs without a common vertex that pass through each other
    u64 self_contacts = 0;      // triangle pairs without a common vertex that touch without crossing
    u32 first_a = kNoTri, first_b = kNoTri;  // one crossing pair (original triangle indices)
};
// self_test: also look for self-intersections (a BVH self-query), giving up after
// `budget` triangle-pair tests (self_checked stays false then).
MeshReport diagnose(const Mesh& M, bool self_test = true, u64 budget = 200000000ull);
// Fills Mesh::obb_* (called by Mesh::build).
void compute_obb(Mesh& M);
// The same triangles (same original indices) expressed in the frame of the mesh's
// oriented box, with a tree built there:  x_original = R * x_copy,  R = transpose(obb_ax).
std::shared_ptr<Mesh> principal_frame_copy(const Mesh& M);

struct PairAnswer {
    bool within = false;     // some triangle pair at distance <= dmax was found
    bool exact = false;      // completed in-range search without early exit, not a bound on metric error
    bool incomplete = false; // budget exhausted: nothing is proven
    double dist = 0;         // best distance found (valid if any pair was tested)
    double lower = 0;        // certified lower bound on the true distance
    double pa[3] = {0, 0, 0};  // witness points, world frame
    double pb[3] = {0, 0, 0};
    u32 ta = kNoTri, tb = kNoTri;  // witness triangles, BVH order (use Mesh::tri_id for original ids)
    u32 visits = 0, tri_tests = 0;
};

// Minimum-distance query between two placed meshes (double precision).  With
// `certify` the result is a certified lower bound that equals the distance whenever
// the closest-point search was right (see PairParams::certify); the engine decides
// with it, while the plain form is the measuring tool.  `tie` and `decide`: see
// PairParams (the distance is then the minimum to within `tie`, and whether it is
// within `decide` or within `stop` is answered exactly as without the tolerance).
PairAnswer pair_distance(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double dmax, double stop,
                         u32 seed_ta = kNoTri, u32 seed_tb = kNoTri, u32 max_visits = 0, bool certify = false, double tie = 0.0,
                         double decide = 0.0);

// Same query evaluated with the float32 instantiation of the kernel (what the GPU
// runs in float mode); used to measure the float/double discrepancy on the CPU.
PairAnswer pair_distance_f32(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double dmax, double stop);

// O(n*m) reference: tests every triangle pair.  For verification only.
// certify_above >= 0 applies the certified rule to every triangle pair farther than that.
PairAnswer pair_distance_brute(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double certify_above = -1.0);

}  // namespace fc
