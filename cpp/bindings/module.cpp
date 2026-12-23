// module.cpp: pybind11 bindings (Python module fabclash._fabclash).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include "fabclash/filter.hpp"
#include "fabclash/mesh.hpp"
#include "fabclash/meshquery.hpp"
#include "fabclash/parallel.hpp"
#include "fabclash/scene.hpp"
#include "fabclash/tlas.hpp"
#ifdef FABCLASH_HAS_CUDA
#include "fabclash/gpu.hpp"
#endif

namespace py = pybind11;
using namespace fc;

using arr_d = py::array_t<double, py::array::c_style | py::array::forcecast>;
using arr_u = py::array_t<u32, py::array::c_style | py::array::forcecast>;

namespace {

u16 checked_class(unsigned id) {
    if (id >= Scene::kMaxClasses) throw std::invalid_argument("class id out of range");
    return static_cast<u16>(id);
}

Scene::Roles class_roles(const std::vector<unsigned>& from, const std::vector<unsigned>& to) {
    Scene::Roles roles;
    for (auto id : from) roles.from.set(checked_class(id));
    for (auto id : to) roles.to.set(checked_class(id));
    return roles;
}

Xform xf_from(const arr_d& m) {
    if (m.ndim() != 2 || m.shape(0) != 4 || m.shape(1) != 4) throw std::invalid_argument("transform must be a 4x4 matrix");
    return Xform::from_matrix4(m.data());
}

// (n,4,4) array -> n transforms
std::vector<Xform> xfs_from(const arr_d& m) {
    if (m.ndim() != 3 || m.shape(1) != 4 || m.shape(2) != 4) throw std::invalid_argument("transforms must have shape (n,4,4)");
    std::vector<Xform> v(static_cast<size_t>(m.shape(0)));
    for (size_t i = 0; i < v.size(); ++i) v[i] = Xform::from_matrix4(m.data() + 16 * i);
    return v;
}

py::array_t<double> vec3(const double* p) {
    py::array_t<double> a(3);
    auto w = a.mutable_unchecked<1>();
    for (int k = 0; k < 3; ++k) w(k) = p[k];
    return a;
}

Box3d box_from(const arr_d& lo, const arr_d& hi) {
    if (lo.size() != 3 || hi.size() != 3) throw std::invalid_argument("box corners must have 3 components");
    Box3d b;
    for (int k = 0; k < 3; ++k) {
        b.lo[k] = lo.data()[k];
        b.hi[k] = hi.data()[k];
    }
    return b;
}

py::dict answer_dict(const PairAnswer& r, const Mesh& A, const Mesh& B) {
    py::dict d;
    d["within"] = r.within;
    d["exact"] = r.exact;
    d["incomplete"] = r.incomplete;
    d["dist"] = r.dist;
    d["lower"] = r.lower;
    d["pa"] = vec3(r.pa);
    d["pb"] = vec3(r.pb);
    d["ta"] = r.ta == kNoTri ? -1 : static_cast<long long>(A.tri_id[r.ta]);
    d["tb"] = r.tb == kNoTri ? -1 : static_cast<long long>(B.tri_id[r.tb]);
    d["visits"] = r.visits;
    d["tri_tests"] = r.tri_tests;
    return d;
}

// One strict, unlimited-radius query, in A's coordinates. Keep the BVH leaf
// indices until we have checked each witness against the actual face. This
// costs O(1) after traversal, with no reverse lookup by original triangle id.
py::dict measure_pair(const Scene& s, u32 a, u32 b, u32 max_visits) {
    if (a == b || !s.alive(a) || !s.alive(b)) throw std::invalid_argument("measure_pair: expected two distinct live instances");
    // Retain immutable assets and copy poses before releasing the GIL. In
    // particular, a later insertion can relocate the instance vector.
    const auto asset_a = s.mesh_ptr(s.mesh_of(a)), asset_b = s.mesh_ptr(s.mesh_of(b));
    const Mesh& A = *asset_a;
    const Mesh& B = *asset_b;
    const Xform xa = s.transform(a);
    const auto rel = make_rel<double>(xa, s.transform(b));
    Xform xb;
    double scale = A.max_abs + B.max_abs;
    double offset = 0.0;
    for (int i = 0; i < 3; ++i) {
        std::copy_n(rel.R[i], 3, xb.R[i]);
        xb.t[i] = rel.t[i];
        scale += std::fabs(rel.t[i]);
        offset = std::max(offset, std::fabs(xa.t[i]));
    }
    PairAnswer r;
    {
        py::gil_scoped_release nogil;
        r = pair_distance(A, Xform::identity(), B, xb, 1e150, 0.0, kNoTri, kNoTri, max_visits, true);
    }
    double witness = std::numeric_limits<double>::infinity(), surface_error = witness;
    if (r.ta != kNoTri && r.tb != kNoTri) {
        Vec3<double> at[3], bt[3];
        load_tri(A.tri.data() + 9 * static_cast<size_t>(r.ta), at);
        load_tri_xf(B.tri.data() + 9 * static_cast<size_t>(r.tb), rel, bt);
        const Vec3<double> p(r.pa[0], r.pa[1], r.pa[2]), q(r.pb[0], r.pb[1], r.pb[2]);
        const double ep = len2(p - closest_on_triangle(p, at[0], at[1], at[2]));
        const double eq = len2(q - closest_on_triangle(q, bt[0], bt[1], bt[2]));
        if (std::isfinite(ep) && std::isfinite(eq)) surface_error = std::sqrt(std::max(ep, eq));
        witness = std::sqrt(len2(p - q));
        // Only the displayed points need the world translation.
        const double pa[] = {p.x, p.y, p.z}, pb[] = {q.x, q.y, q.z};
        xa.apply(pa, r.pa);
        xa.apply(pb, r.pb);
    }
    py::dict d = answer_dict(r, A, B);
    d["witness_m"] = witness;
    d["surface_error_m"] = surface_error;
    d["scale_m"] = scale;
    d["world_scale_m"] = scale + offset;
    return d;
}

py::tuple candidate_arrays(const std::vector<Candidate>& c) {
    const py::ssize_t n = static_cast<py::ssize_t>(c.size());
    py::array_t<u32> a(n), b(n);
    py::array_t<double> req(n);
    for (py::ssize_t i = 0; i < n; ++i) {
        a.mutable_data()[i] = c[i].a;
        b.mutable_data()[i] = c[i].b;
        req.mutable_data()[i] = c[i].required;
    }
    return py::make_tuple(a, b, req);
}

py::dict stats_dict(const Stats& s) {
    py::dict d;
    d["candidates"] = s.candidates;
    d["projected"] = s.projected;
    d["reused"] = s.reused;
    d["evaluated"] = s.evaluated;
    d["skipped"] = s.skipped;
    d["visits"] = s.visits;
    d["tri_tests"] = s.tri_tests;
    d["clashes"] = s.clashes;
    d["touching"] = s.touching;
    d["inside_tests"] = s.inside_tests;
    d["t_broad"] = s.t_broad;
    d["t_narrow"] = s.t_narrow;
    d["t_total"] = s.t_total;
    d["t_distance"] = s.t_distance;
    d["t_penetration"] = s.t_penetration;
    d["t_inside"] = s.t_inside;
    return d;
}

void add_filter_stats(py::dict& d, const FilterStats& f) {
    d["filter_pairs"] = f.pairs;
    d["filter_clear"] = f.clear;
    d["filter_near"] = f.near;
    d["filter_unknown"] = f.unknown;
    d["t_prepare"] = f.t_prepare;
    d["t_filter"] = f.t_filter;
    d["t_upload"] = f.t_upload;
    d["t_kernel"] = f.t_kernel;
    d["t_download"] = f.t_download;
}

py::dict flags_dict(const std::vector<Candidate>& c, const std::vector<FilterPair>& fp, const std::vector<u8>& flags) {
    const py::ssize_t n = static_cast<py::ssize_t>(c.size());
    py::array_t<u32> a(n), b(n);
    py::array_t<double> req(n), dmax(n);
    py::array_t<u8> f(n);
    for (py::ssize_t i = 0; i < n; ++i) {
        a.mutable_data()[i] = c[static_cast<size_t>(i)].a;
        b.mutable_data()[i] = c[static_cast<size_t>(i)].b;
        req.mutable_data()[i] = c[static_cast<size_t>(i)].required;
        dmax.mutable_data()[i] = static_cast<double>(fp[static_cast<size_t>(i)].dmax);
        f.mutable_data()[i] = flags[static_cast<size_t>(i)];
    }
    py::dict d;
    d["a"] = a;
    d["b"] = b;
    d["required"] = req;
    d["dmax"] = dmax;
    d["flags"] = f;
    return d;
}

#ifdef FABCLASH_HAS_CUDA
void sync_meshes(GpuBackend& g, Scene& s) {
    if (!g.holds(s.meshes())) g.set_meshes(s.meshes());
}
#endif

// Violations as a dict of parallel numpy arrays (cheap even for very many of them).
py::dict clash_dict(const std::vector<Clash>& v) {
    const py::ssize_t n = static_cast<py::ssize_t>(v.size());
    py::array_t<u32> a(n), b(n);
    py::array_t<u8> status(n);
    py::array_t<bool> exact(n);
    py::array_t<double> dist(n), req(n);
    py::array_t<double> pa({n, static_cast<py::ssize_t>(3)}), pb({n, static_cast<py::ssize_t>(3)});
    py::array_t<long long> ta(n), tb(n);
    for (py::ssize_t i = 0; i < n; ++i) {
        const Clash& c = v[static_cast<size_t>(i)];
        a.mutable_data()[i] = c.a;
        b.mutable_data()[i] = c.b;
        status.mutable_data()[i] = static_cast<u8>(c.status);
        exact.mutable_data()[i] = c.exact;
        dist.mutable_data()[i] = c.distance;
        req.mutable_data()[i] = c.required;
        for (int k = 0; k < 3; ++k) {
            pa.mutable_data()[3 * i + k] = c.pa[k];
            pb.mutable_data()[3 * i + k] = c.pb[k];
        }
        ta.mutable_data()[i] = c.ta == kNoTri ? -1 : static_cast<long long>(c.ta);
        tb.mutable_data()[i] = c.tb == kNoTri ? -1 : static_cast<long long>(c.tb);
    }
    py::dict d;
    d["a"] = a;
    d["b"] = b;
    d["status"] = status;
    d["exact"] = exact;
    d["distance"] = dist;
    d["required"] = req;
    d["pa"] = pa;
    d["pb"] = pb;
    d["ta"] = ta;
    d["tb"] = tb;
    return d;
}

py::array_t<double> mat4(const Xform& x) {
    py::array_t<double> a({static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(4)});
    double* p = a.mutable_data();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) p[4 * i + j] = x.R[i][j];
        p[4 * i + 3] = x.t[i];
    }
    p[12] = p[13] = p[14] = 0.0;
    p[15] = 1.0;
    return a;
}

py::dict sweep_dict(const SweepResult& r) {
    const py::ssize_t n = static_cast<py::ssize_t>(r.hits.size());
    py::array_t<u32> a(n), b(n);
    py::array_t<u8> status(n);
    py::array_t<bool> cert(n), viol(n);
    py::array_t<double> t(n), tc(n), dist(n), req(n);
    py::array_t<double> pa({n, static_cast<py::ssize_t>(3)}), pb({n, static_cast<py::ssize_t>(3)});
    for (py::ssize_t i = 0; i < n; ++i) {
        const SweepHit& h = r.hits[static_cast<size_t>(i)];
        a.mutable_data()[i] = h.a;
        b.mutable_data()[i] = h.b;
        status.mutable_data()[i] = static_cast<u8>(h.status);
        cert.mutable_data()[i] = h.certified;
        viol.mutable_data()[i] = h.violating;
        t.mutable_data()[i] = h.t;
        tc.mutable_data()[i] = h.t_clear;
        dist.mutable_data()[i] = h.distance;
        req.mutable_data()[i] = h.required;
        for (int k = 0; k < 3; ++k) {
            pa.mutable_data()[3 * i + k] = h.pa[k];
            pb.mutable_data()[3 * i + k] = h.pb[k];
        }
    }
    py::dict hits;
    hits["a"] = a;
    hits["b"] = b;
    hits["t"] = t;
    hits["t_clear"] = tc;
    hits["status"] = status;
    hits["certified"] = cert;
    hits["violating"] = viol;
    hits["distance"] = dist;
    hits["required"] = req;
    hits["pa"] = pa;
    hits["pb"] = pb;
    py::dict d;
    d["t_safe"] = r.t_safe;
    d["certified"] = r.certified;
    d["clear"] = r.clear;
    d["hits"] = hits;
    d["initial"] = clash_dict(r.initial);
    d["pairs"] = r.pairs;
    d["steps"] = r.steps;
    d["box_steps"] = r.box_steps;
    d["resting"] = r.resting;
    d["rigid"] = r.rigid;
    d["sampled"] = r.sampled;
    d["seconds"] = r.seconds;
    return d;
}

}  // namespace

PYBIND11_MODULE(_fabclash, m) {
    m.doc() = "fabclash native core: exact collision / clearance checking for mesh digital twins";

    // ------------------------------------------------------------------ primitives
    m.def(
        "tri_tri_dist2",
        [](const arr_d& A, const arr_d& B) {
            if (A.ndim() != 3 || A.shape(1) != 3 || A.shape(2) != 3 || B.ndim() != 3 || B.shape(1) != 3 || B.shape(2) != 3 ||
                A.shape(0) != B.shape(0))
                throw std::invalid_argument("expected two arrays of shape (n,3,3)");
            const py::ssize_t n = A.shape(0);
            py::array_t<double> d2(n);
            py::array_t<double> pa({n, static_cast<py::ssize_t>(3)});
            py::array_t<double> pb({n, static_cast<py::ssize_t>(3)});
            const double* a = A.data();
            const double* b = B.data();
            double* o = d2.mutable_data();
            double* oa = pa.mutable_data();
            double* ob = pb.mutable_data();
            {
                py::gil_scoped_release nogil;
                for (py::ssize_t i = 0; i < n; ++i) {
                    Vec3<double> At[3], Bt[3], p(0, 0, 0), q(0, 0, 0);
                    load_tri(a + 9 * i, At);
                    load_tri(b + 9 * i, Bt);
                    o[i] = tri_tri_dist2(At, Bt, p, q);
                    for (int k = 0; k < 3; ++k) {
                        oa[3 * i + k] = p[k];
                        ob[3 * i + k] = q[k];
                    }
                }
            }
            return py::make_tuple(d2, pa, pb);
        },
        "Squared distance between n pairs of triangles (double). Returns (d2, pa, pb).");

    m.def(
        "tri_tri_dist2_f32",
        [](const arr_d& A, const arr_d& B) {
            if (A.ndim() != 3 || A.shape(1) != 3 || A.shape(2) != 3 || B.ndim() != 3 || B.shape(1) != 3 || B.shape(2) != 3 ||
                A.shape(0) != B.shape(0))
                throw std::invalid_argument("expected two arrays of shape (n,3,3)");
            const py::ssize_t n = A.shape(0);
            py::array_t<double> d2(n);
            const double* a = A.data();
            const double* b = B.data();
            double* o = d2.mutable_data();
            for (py::ssize_t i = 0; i < n; ++i) {
                Vec3<float> At[3], Bt[3], p(0, 0, 0), q(0, 0, 0);
                for (int v = 0; v < 3; ++v) {
                    At[v] = Vec3<float>(float(a[9 * i + 3 * v]), float(a[9 * i + 3 * v + 1]), float(a[9 * i + 3 * v + 2]));
                    Bt[v] = Vec3<float>(float(b[9 * i + 3 * v]), float(b[9 * i + 3 * v + 1]), float(b[9 * i + 3 * v + 2]));
                }
                o[i] = static_cast<double>(tri_tri_dist2(At, Bt, p, q));
            }
            return d2;
        },
        "Same as tri_tri_dist2 but evaluated with the float32 instantiation of the kernel.");

    m.def(
        "tri_certified",
        [](const arr_d& A, const arr_d& B, bool f32) {
            if (A.ndim() != 3 || A.shape(1) != 3 || A.shape(2) != 3 || B.ndim() != 3 || B.shape(1) != 3 || B.shape(2) != 3 ||
                A.shape(0) != B.shape(0))
                throw std::invalid_argument("expected two arrays of shape (n,3,3)");
            const py::ssize_t n = A.shape(0);
            py::array_t<double> up(n), lo(n);
            const double* a = A.data();
            const double* b = B.data();
            for (py::ssize_t i = 0; i < n; ++i) {
                if (f32) {
                    Vec3<float> At[3], Bt[3], p(0, 0, 0), q(0, 0, 0);
                    for (int v = 0; v < 3; ++v) {
                        At[v] = Vec3<float>(float(a[9 * i + 3 * v]), float(a[9 * i + 3 * v + 1]), float(a[9 * i + 3 * v + 2]));
                        Bt[v] = Vec3<float>(float(b[9 * i + 3 * v]), float(b[9 * i + 3 * v + 1]), float(b[9 * i + 3 * v + 2]));
                    }
                    const float d2 = tri_tri_dist2(At, Bt, p, q);
                    up.mutable_data()[i] = std::sqrt(static_cast<double>(d2));
                    lo.mutable_data()[i] = d2 > 0.0f ? static_cast<double>(tri_gap_lower_bound(At, Bt, p, q)) : 0.0;
                } else {
                    Vec3<double> At[3], Bt[3], p(0, 0, 0), q(0, 0, 0);
                    load_tri(a + 9 * i, At);
                    load_tri(b + 9 * i, Bt);
                    const double d2 = tri_tri_dist2(At, Bt, p, q);
                    up.mutable_data()[i] = std::sqrt(d2);
                    lo.mutable_data()[i] = d2 > 0.0 ? tri_gap_lower_bound(At, Bt, p, q) : 0.0;
                }
            }
            return py::make_tuple(up, lo);
        },
        py::arg("A"), py::arg("B"), py::arg("f32") = false,
        "For n triangle pairs: (distance found by the search, lower bound proven by its witness direction).\n"
        "f32=True evaluates both in float32, as the GPU filter does.");

    // ------------------------------------------------------------------ Mesh
    py::class_<Mesh, std::shared_ptr<Mesh>>(m, "Mesh")
        .def(py::init([](const arr_d& v, const arr_u& t, int max_leaf) {
                 if (v.ndim() != 2 || v.shape(1) != 3) throw std::invalid_argument("vertices must have shape (n,3)");
                 if (t.ndim() != 2 || t.shape(1) != 3) throw std::invalid_argument("triangles must have shape (m,3)");
                 auto M = std::make_shared<Mesh>();
                 const double* vp = v.data();
                 const u32* tp = t.data();
                 const size_t nv = static_cast<size_t>(v.shape(0)), nt = static_cast<size_t>(t.shape(0));
                 {
                     py::gil_scoped_release nogil;
                     M->build(vp, nv, tp, nt, max_leaf);
                 }
                 return M;
             }),
             py::arg("vertices"), py::arg("triangles"), py::arg("max_leaf") = 4)
        .def_readonly("num_tris", &Mesh::num_tris)
        .def_readonly("num_verts", &Mesh::num_verts)
        .def_readonly("depth", &Mesh::depth)
        .def_readonly("closed", &Mesh::closed)
        .def_readonly("sphere_r", &Mesh::sphere_r)
        .def_readonly("max_abs", &Mesh::max_abs)
        .def_readonly("max_edge", &Mesh::max_edge)
        .def("geometry", [](const Mesh& m) {
            py::array_t<double> v({py::ssize_t(m.num_verts), py::ssize_t(3)});
            py::array_t<u32> t({py::ssize_t(m.num_tris), py::ssize_t(3)});
            std::copy(m.vpos.begin(), m.vpos.end(), v.mutable_data());
            for (size_t i = 0; i < m.num_tris; ++i)
                std::copy_n(m.tri_v.data() + 3 * i, 3, t.mutable_data() + 3 * static_cast<size_t>(m.tri_id[i]));
            return py::make_tuple(v, t);
        }, "Copies of local welded vertices and indexed faces in original triangle order.")
        .def_property_readonly("num_nodes", [](const Mesh& M) { return M.nodes.size(); })
        .def_property_readonly("num_components", [](const Mesh& M) { return M.comp_rep.size(); })
        .def_property_readonly("lo", [](const Mesh& M) { return vec3(M.lo); })
        .def_property_readonly("hi", [](const Mesh& M) { return vec3(M.hi); })
        .def_property_readonly("interior",
                               [](const Mesh& M) {
                                   const py::ssize_t n = static_cast<py::ssize_t>(M.interior.size() / 4);
                                   py::array_t<double> a({n, static_cast<py::ssize_t>(4)});
                                   std::copy(M.interior.begin(), M.interior.end(), a.mutable_data());
                                   return a;
                               })
        .def_readonly("obb_tight", &Mesh::obb_tight)
        .def_property_readonly("obb_center", [](const Mesh& M) { return vec3(M.obb_c); })
        .def_property_readonly("obb_half", [](const Mesh& M) { return vec3(M.obb_h); })
        .def_property_readonly("obb_axes",
                               [](const Mesh& M) {
                                   py::array_t<double> a({static_cast<py::ssize_t>(3), static_cast<py::ssize_t>(3)});
                                   for (int i = 0; i < 3; ++i)
                                       for (int j = 0; j < 3; ++j) a.mutable_data()[3 * i + j] = M.obb_ax[i][j];
                                   return a;
                               })
        .def(
            "diagnose",
            [](const Mesh& M, bool self_test, u64 budget) {
                MeshReport r;
                {
                    py::gil_scoped_release nogil;
                    r = diagnose(M, self_test, budget);
                }
                py::dict d;
                d["triangles"] = r.triangles;
                d["vertices"] = r.vertices;
                d["components"] = r.components;
                d["degenerate"] = r.degenerate;
                d["open_edges"] = r.open_edges;
                d["nonmanifold_edges"] = r.nonmanifold_edges;
                d["misoriented_edges"] = r.misoriented_edges;
                d["closed"] = r.closed;
                d["inward"] = r.inward;
                d["volume"] = r.volume;
                d["area"] = r.area;
                d["self_checked"] = r.self_checked;
                d["self_crossings"] = r.self_crossings;
                d["self_contacts"] = r.self_contacts;
                d["first_crossing"] = py::make_tuple(r.first_a == kNoTri ? -1 : static_cast<long long>(r.first_a),
                                                     r.first_b == kNoTri ? -1 : static_cast<long long>(r.first_b));
                return d;
            },
            py::arg("self_test") = true, py::arg("budget") = 200000000ull,
            "Input-data report: open / non-manifold / misoriented edges, degenerate faces, orientation, self-intersections.")
        .def(
            "winding",
            [](const Mesh& M, const arr_d& P) {
                if (P.ndim() != 2 || P.shape(1) != 3) throw std::invalid_argument("points must have shape (n,3)");
                const py::ssize_t n = P.shape(0);
                py::array_t<int> w(n);
                for (py::ssize_t i = 0; i < n; ++i) w.mutable_data()[i] = mesh_winding(M, P.data() + 3 * i);
                return w;
            },
            "Winding number of the surface around each point (mesh-local frame); -1000000 = undecidable.")
        .def(
            "point_distance",
            [](const Mesh& M, const arr_d& P) {
                if (P.ndim() != 2 || P.shape(1) != 3) throw std::invalid_argument("points must have shape (n,3)");
                const py::ssize_t n = P.shape(0);
                py::array_t<double> d(n);
                for (py::ssize_t i = 0; i < n; ++i)
                    d.mutable_data()[i] = std::sqrt(mesh_point_dist2(M, P.data() + 3 * i, std::numeric_limits<double>::max()));
                return d;
            },
            "Distance from each point to the surface (mesh-local frame).");

    m.def(
        "pair_distance",
        [](const std::shared_ptr<Mesh>& A, const arr_d& XA, const std::shared_ptr<Mesh>& B, const arr_d& XB, double dmax,
           double stop, unsigned max_visits, bool certify, double tie, double decide) {
            const Xform xa = xf_from(XA), xb = xf_from(XB);
            PairAnswer r;
            {
                py::gil_scoped_release nogil;
                r = pair_distance(*A, xa, *B, xb, dmax, stop, kNoTri, kNoTri, max_visits, certify, tie, decide);
            }
            return answer_dict(r, *A, *B);
        },
        py::arg("mesh_a"), py::arg("xf_a"), py::arg("mesh_b"), py::arg("xf_b"), py::arg("dmax") = 1e150, py::arg("stop") = 0.0,
        py::arg("max_visits") = 0u, py::arg("certify") = false, py::arg("tie") = 0.0, py::arg("decide") = 0.0,
        "Minimum distance between two placed meshes via simultaneous BVH traversal (double).  certify=True returns the\n"
        "certified lower bound the engine decides with (equal to the distance unless the search was ill-conditioned).");

    m.def(
        "pair_distance_f32",
        [](const std::shared_ptr<Mesh>& A, const arr_d& XA, const std::shared_ptr<Mesh>& B, const arr_d& XB, double dmax,
           double stop) {
            const Xform xa = xf_from(XA), xb = xf_from(XB);
            A->ensure_float();
            B->ensure_float();
            const PairAnswer r = pair_distance_f32(*A, xa, *B, xb, dmax, stop);
            return answer_dict(r, *A, *B);
        },
        py::arg("mesh_a"), py::arg("xf_a"), py::arg("mesh_b"), py::arg("xf_b"), py::arg("dmax") = 1e15, py::arg("stop") = 0.0,
        "Same query with the float32 kernel (the arithmetic the GPU uses in float mode).");

    m.def(
        "pair_distance_brute",
        [](const std::shared_ptr<Mesh>& A, const arr_d& XA, const std::shared_ptr<Mesh>& B, const arr_d& XB) {
            const Xform xa = xf_from(XA), xb = xf_from(XB);
            PairAnswer r;
            {
                py::gil_scoped_release nogil;
                r = pair_distance_brute(*A, xa, *B, xb);
            }
            return answer_dict(r, *A, *B);
        },
        "O(n*m) reference minimum distance (verification only).");

    m.def(
        "penetration_exceeds",
        [](const std::shared_ptr<Mesh>& A, const arr_d& XA, const std::shared_ptr<Mesh>& B, const arr_d& XB, double eps_touch,
           double eps_depth) {
            const Xform xa = xf_from(XA), xb = xf_from(XB);
            PenetrationStats st;
            const bool hard = penetration_exceeds(*A, xa, *B, xb, eps_touch, eps_depth, &st);
            return py::make_tuple(hard, st.touching_pairs, st.probes);
        },
        py::arg("mesh_a"), py::arg("xf_a"), py::arg("mesh_b"), py::arg("xf_b"), py::arg("eps_touch") = 1e-6,
        py::arg("eps_depth") = 5e-4, "Do two touching meshes interpenetrate by more than eps_depth? Returns (hard, pairs, probes).");

    m.def(
        "contains_component",
        [](const std::shared_ptr<Mesh>& outer, const arr_d& Xo, const std::shared_ptr<Mesh>& inner, const arr_d& Xi) {
            return contains_component(*outer, xf_from(Xo), *inner, xf_from(Xi));
        },
        "Is a connected component of `inner` inside the solid `outer`? 1 yes, 0 no, -1 undecidable.");

    // ------------------------------------------------------------------ DynamicTree
    py::class_<DynamicTree>(m, "DynamicTree")
        .def(py::init<>())
        .def("insert", [](DynamicTree& t, const arr_d& lo, const arr_d& hi, u32 item) { return t.insert(box_from(lo, hi), item); })
        .def("update", [](DynamicTree& t, i32 proxy, const arr_d& lo, const arr_d& hi) { t.update(proxy, box_from(lo, hi)); })
        .def("remove", &DynamicTree::remove)
        .def("query",
             [](const DynamicTree& t, const arr_d& lo, const arr_d& hi) {
                 std::vector<u32> out;
                 t.query(box_from(lo, hi), [&](u32 item) { out.push_back(item); });
                 return out;
             })
        .def("validate", &DynamicTree::validate)
        .def("cost", &DynamicTree::cost)
        .def_property_readonly("height", &DynamicTree::height)
        .def_property_readonly("size", &DynamicTree::size);

    // ------------------------------------------------------------------ Scene
    py::enum_<Policy>(m, "Policy")
        .value("CHECK", Policy::Check)
        .value("IGNORE", Policy::Ignore)
        .value("ALLOW_CONTACT", Policy::AllowContact);
    py::enum_<Status>(m, "Status")
        .value("CLEAR", Status::Clear)
        .value("CLEARANCE", Status::Clearance)
        .value("CONTACT", Status::Contact)
        .value("HARD", Status::Hard)
        .value("CONTAINED", Status::Contained)
        .value("UNKNOWN", Status::Unknown);

    py::class_<Options>(m, "Options")
        .def(py::init([](double eps_touch, double eps_clear, double eps_depth, double cache_margin, int threads, bool any_hit,
                         bool use_cache, bool classify, u32 max_visits, u32 parallel_min, bool use_obb) {
                 Options o;
                 o.eps_touch = eps_touch;
                 o.eps_clear = eps_clear;
                 o.eps_depth = eps_depth;
                 o.cache_margin = cache_margin;
                 o.threads = threads;
                 o.any_hit = any_hit;
                 o.use_cache = use_cache;
                 o.classify = classify;
                 o.max_visits = max_visits;
                 o.parallel_min = parallel_min;
                 o.use_obb = use_obb;
                 return o;
             }),
             py::kw_only(), py::arg("eps_touch") = 1e-6, py::arg("eps_clear") = 1e-9, py::arg("eps_depth") = 5e-4,
             py::arg("cache_margin") = 0.05, py::arg("threads") = 0, py::arg("any_hit") = false, py::arg("use_cache") = true,
             py::arg("classify") = true, py::arg("max_visits") = 0u, py::arg("parallel_min") = 24u, py::arg("use_obb") = true)
        .def_readwrite("eps_touch", &Options::eps_touch)
        .def_readwrite("eps_clear", &Options::eps_clear)
        .def_readwrite("eps_depth", &Options::eps_depth)
        .def_readwrite("cache_margin", &Options::cache_margin)
        .def_readwrite("threads", &Options::threads)
        .def_readwrite("any_hit", &Options::any_hit)
        .def_readwrite("use_cache", &Options::use_cache)
        .def_readwrite("classify", &Options::classify)
        .def_readwrite("max_visits", &Options::max_visits)
        .def_readwrite("parallel_min", &Options::parallel_min)
        .def_readwrite("use_projection", &Options::use_projection)
        .def_readwrite("reuse_clearance", &Options::reuse_clearance)
        .def("copy", [](const Options& o) { return o; })
        .def_readwrite("use_obb", &Options::use_obb);

#ifdef FABCLASH_HAS_CUDA
    py::class_<GpuBackend>(m, "Gpu")
        .def(py::init<>(), "Open CUDA device 0; raises RuntimeError when there is none.")
        .def_property_readonly("device", &GpuBackend::device)
        .def_property_readonly("mesh_bytes", &GpuBackend::mesh_bytes)
        .def_property_readonly("num_meshes", &GpuBackend::num_meshes);
#endif

    py::class_<Scene>(m, "Scene")
        .def(py::init<>())
        .def("group_of", &Scene::group_of)
        .def("fork", &Scene::fork, py::arg("protect_margins") = false,
             "Independent editing snapshot. Immutable mesh assets are shared.")
        .def("add_mesh", &Scene::add_mesh, py::arg("mesh"), py::arg("principal_frame") = true,
             "Register an asset.  One that runs along a diagonal of its own frame is held re-expressed in its principal\n"
             "frame (invisible to the caller); principal_frame=False keeps it as supplied.")
        .def("in_principal_frame", [](const Scene& s, u32 id) {
            if (id >= s.num_meshes()) throw std::invalid_argument("unknown mesh");
            return s.in_principal_frame(id);
        })
        .def(
            "add_instance",
            [](Scene& s, u32 mesh, const arr_d& xf, unsigned cls, double clearance, u32 group, u32 zone, double tolerance) {
                return s.add_instance(mesh, xf_from(xf), checked_class(cls), clearance, group, zone, tolerance);
            },
            py::arg("mesh"), py::arg("xf"), py::arg("cls") = 0u, py::arg("clearance") = 0.0, py::arg("group") = 0u,
            py::arg("zone") = 0u, py::arg("tolerance") = 0.0)
        .def(
            "insert",
            [](Scene& s, u32 mesh, const arr_d& xf, unsigned cls, double clearance, u32 group, u32 zone, const Options& o,
               double tolerance) {
                const Xform x = xf_from(xf);
                py::gil_scoped_release nogil;
                return s.insert(mesh, x, checked_class(cls), clearance, group, zone, o, nullptr, tolerance);
            },
            py::arg("mesh"), py::arg("xf"), py::arg("cls") = 0u, py::arg("clearance") = 0.0, py::arg("group") = 0u,
            py::arg("zone") = 0u, py::arg("options") = Options(), py::arg("tolerance") = 0.0,
            "Editing: add an object and update the violation set; returns its id.")
        .def("remove_instance", &Scene::remove_instance, "Editing: remove an object together with the violations it took part in.")
        .def("alive", &Scene::alive)
        .def(
            "add_instances",
            [](Scene& s, const arr_u& mesh, const arr_d& xf, const arr_u& cls, const arr_d& clearance, const arr_u& group,
               const arr_u& zone, const py::object& tolerance) {
                const std::vector<Xform> x = xfs_from(xf);
                const size_t n = x.size();
                if (static_cast<size_t>(mesh.size()) != n || static_cast<size_t>(cls.size()) != n ||
                    static_cast<size_t>(clearance.size()) != n || static_cast<size_t>(group.size()) != n ||
                    static_cast<size_t>(zone.size()) != n)
                    throw std::invalid_argument("add_instances: all arrays must have the same length");
                arr_d tol;
                if (!tolerance.is_none()) {
                    tol = tolerance.cast<arr_d>();
                    if (static_cast<size_t>(tol.size()) != n) throw std::invalid_argument("add_instances: tolerance has the wrong length");
                }
                for (size_t i = 0; i < n; ++i) {
                    checked_class(cls.data()[i]);
                    const double pad = tolerance.is_none() ? 0.0 : tol.data()[i];
                    if (mesh.data()[i] >= s.num_meshes() || !std::isfinite(clearance.data()[i]) ||
                        clearance.data()[i] < 0 || !std::isfinite(pad) || pad < 0)
                        throw std::invalid_argument("add_instances: invalid mesh, clearance or tolerance");
                }
                u32 first = static_cast<u32>(s.num_instances());
                for (size_t i = 0; i < n; ++i)
                    s.add_instance(mesh.data()[i], x[i], checked_class(cls.data()[i]), clearance.data()[i], group.data()[i],
                                   zone.data()[i], tolerance.is_none() ? 0.0 : tol.data()[i]);
                return first;
            },
            py::arg("mesh"), py::arg("xf"), py::arg("cls"), py::arg("clearance"), py::arg("group"), py::arg("zone"),
            py::arg("tolerance") = py::none(),
            "Bulk insert; returns the id of the first new instance (ids are consecutive).")
        .def(
            "set_rule",
            [](Scene& s, unsigned ca, unsigned cb, double clearance, Policy policy, bool same_zone_only) {
                s.set_rule(checked_class(ca), checked_class(cb), clearance, policy, same_zone_only);
            },
            py::arg("class_a"), py::arg("class_b"), py::arg("clearance") = 0.0, py::arg("policy") = Policy::Check,
            py::arg("same_zone_only") = false)
        .def("set_pair_policy", &Scene::set_pair_policy)
        .def("pair_policy", &Scene::pair_policy, py::arg("a"), py::arg("b"),
             "Explicit pair override only. None means the class rule applies, subject to group exclusions.")
        .def("clear_pair_policy", &Scene::clear_pair_policy, py::arg("a"), py::arg("b"),
             "Remove a named override. Run check_all after changing rules.")
        .def("class_rule", &Scene::class_rule, py::arg("class_a"), py::arg("class_b"),
             "Class defaults (clearance, policy, same_zone_only), before instance margins and named overrides.")
        .def("measure_pair", &measure_pair, py::arg("a"), py::arg("b"), py::arg("max_visits") = 0u,
             "Strict FP64 surface query on the original assets. World points, local witness distance and face residual in m. "
             "Does not evaluate clearance policies or solid containment.")
        .def_property_readonly("num_meshes", &Scene::num_meshes)
        .def_property_readonly("num_instances", &Scene::num_instances)
        .def_property_readonly("num_world_triangles", &Scene::num_world_triangles)
        .def_property_readonly("num_clashes", &Scene::num_clashes)
        .def_property_readonly("tree_height", &Scene::tree_height)
        .def_property_readonly("tree_cost", &Scene::tree_cost)
        .def("tree_valid", &Scene::tree_valid)
        .def("mesh", [](const Scene& s, u32 id) {
            if (id >= s.num_meshes()) throw std::invalid_argument("unknown mesh");
            return s.mesh_ptr(id);
        })
        .def("mesh_of", [](const Scene& s, u32 id) {
            if (!s.alive(id)) throw std::invalid_argument("unknown instance");
            return s.mesh_of(id);
        })
        .def("class_of", [](const Scene& s, u32 id) {
            if (!s.alive(id)) throw std::invalid_argument("unknown instance");
            return s.class_of(id);
        })
        .def("transform",
             [](const Scene& s, u32 id) {
                 if (id >= s.num_instances()) throw std::invalid_argument("unknown instance id");
                 const Xform& x = s.transform(id);
                 py::array_t<double> a({static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(4)});
                 double* p = a.mutable_data();
                 for (int i = 0; i < 3; ++i) {
                     for (int j = 0; j < 3; ++j) p[4 * i + j] = x.R[i][j];
                     p[4 * i + 3] = x.t[i];
                 }
                 p[12] = p[13] = p[14] = 0.0;
                 p[15] = 1.0;
                 return a;
             })
        .def("world_box",
             [](const Scene& s, u32 id) {
                 if (id >= s.num_instances()) throw std::invalid_argument("unknown instance id");
                 const Box3d& b = s.world_box(id);
                 return py::make_tuple(vec3(b.lo), vec3(b.hi));
             })
        .def(
            "check_all",
            [](Scene& s, const Options& o) {
                Stats st;
                {
                    py::gil_scoped_release nogil;
                    st = s.check_all(o);
                }
                return stats_dict(st);
            },
            py::arg("options") = Options(), "Plant-wide check from scratch; replaces the violation set.")
        .def(
            "check_roles",
            [](Scene& s, const std::vector<unsigned>& from, const std::vector<unsigned>& to, Options o) {
                const auto roles = class_roles(from, to);
                Stats st;
                std::vector<Clash> rows;
                {
                    py::gil_scoped_release nogil;
                    st = s.check_roles(o, roles, rows);
                }
                return py::make_tuple(stats_dict(st), clash_dict(rows));
            },
            py::arg("classes_a"), py::arg("classes_b"), py::arg("options") = Options(),
            "Class-scoped (stats, violations) without replacing the scene's full violation set.")
        .def(
            "check_all_filtered",
            [](Scene& s, const Options& o, u32 filter_visits) {
                Stats st;
                FilterStats fs;
                {
                    py::gil_scoped_release nogil;
                    st = s.check_all_filtered(
                        o,
                        [&](const std::vector<FilterPair>& fp, std::vector<u8>& flags) {
                            filter_pairs_cpu(s.meshes(), fp.data(), fp.size(), flags.data(), filter_visits, o.threads);
                        },
                        &fs);
                }
                py::dict d = stats_dict(st);
                add_filter_stats(d, fs);
                return d;
            },
            py::arg("options") = Options(), py::arg("filter_visits") = 0u,
            "check_all with the candidates first screened by the float32 filter on the host (the GPU filter's reference).")
        .def(
            "filter_flags",
            [](Scene& s, const Options& o, u32 filter_visits) {
                std::vector<Candidate> c;
                std::vector<FilterPair> fp;
                std::vector<u8> flags;
                {
                    py::gil_scoped_release nogil;
                    for (const auto& mp : s.meshes()) mp->ensure_float();
                    c = s.candidates(o);
                    fp = s.filter_pairs(c, o);
                    flags.assign(c.size(), static_cast<u8>(kFilterUnknown));
                    filter_pairs_cpu(s.meshes(), fp.data(), fp.size(), flags.data(), filter_visits, o.threads);
                }
                return flags_dict(c, fp, flags);
            },
            py::arg("options") = Options(), py::arg("filter_visits") = 0u,
            "The float32 filter's verdict per candidate pair (host): 0 clear, 1 near, 2 no verdict.")
#ifdef FABCLASH_HAS_CUDA
        .def(
            "check_all_gpu",
            [](Scene& s, GpuBackend& g, const Options& o, bool fp64, u32 filter_visits) {
                Stats st;
                FilterStats fs, dev;
                {
                    py::gil_scoped_release nogil;
                    sync_meshes(g, s);
                    st = s.check_all_filtered(
                        o, [&](const std::vector<FilterPair>& fp, std::vector<u8>& flags) {
                            g.filter(fp.data(), fp.size(), flags.data(), filter_visits, fp64, &dev);
                        },
                        &fs);
                }
                fs.t_upload = dev.t_upload;
                fs.t_kernel = dev.t_kernel;
                fs.t_download = dev.t_download;
                py::dict d = stats_dict(st);
                add_filter_stats(d, fs);
                return d;
            },
            py::arg("gpu"), py::arg("options") = Options(), py::arg("fp64") = false, py::arg("filter_visits") = 512u,
            "check_all with the candidates first screened on the GPU; same result as check_all.")
        .def(
            "filter_flags_gpu",
            [](Scene& s, GpuBackend& g, const Options& o, bool fp64, u32 filter_visits) {
                std::vector<Candidate> c;
                std::vector<FilterPair> fp;
                std::vector<u8> flags;
                FilterStats dev;
                {
                    py::gil_scoped_release nogil;
                    sync_meshes(g, s);
                    c = s.candidates(o);
                    fp = s.filter_pairs(c, o);
                    flags.assign(c.size(), static_cast<u8>(kFilterUnknown));
                    g.filter(fp.data(), fp.size(), flags.data(), filter_visits, fp64, &dev);
                }
                py::dict d = flags_dict(c, fp, flags);
                d["t_upload"] = dev.t_upload;
                d["t_kernel"] = dev.t_kernel;
                d["t_download"] = dev.t_download;
                return d;
            },
            py::arg("gpu"), py::arg("options") = Options(), py::arg("fp64") = false, py::arg("filter_visits") = 0u,
            "The filter's verdict per candidate pair, computed on the GPU.")
#endif
        .def(
            "check_all_reference",
            [](const Scene& s, const Options& o) {
                std::vector<Clash> v;
                {
                    py::gil_scoped_release nogil;
                    v = s.check_all_reference(o);
                }
                return clash_dict(v);
            },
            py::arg("options") = Options(), "All-pairs brute-force reference (verification only, small scenes).")
        .def(
            "move",
            [](Scene& s, const arr_u& ids, const arr_d& xf, const Options& o, bool rigid_group) {
                const std::vector<Xform> x = xfs_from(xf);
                if (static_cast<size_t>(ids.size()) != x.size()) throw std::invalid_argument("move: ids and transforms differ in length");
                Stats st;
                {
                    py::gil_scoped_release nogil;
                    st = s.move(ids.data(), x.data(), x.size(), o, rigid_group);
                }
                return stats_dict(st);
            },
            py::arg("ids"), py::arg("xf"), py::arg("options") = Options(), py::arg("rigid_group") = false,
            "Re-place some objects and update the violation set incrementally.")
        .def(
            "drag",
            [](Scene& s, const arr_u& ids, const arr_d& path, const Options& o, bool rigid_group) {
                // path: (steps, n, 4, 4).  Runs the whole edit sequence natively and returns
                // per-step timings, so that latency figures contain no Python overhead.
                if (path.ndim() != 4 || path.shape(2) != 4 || path.shape(3) != 4 || path.shape(1) != ids.size())
                    throw std::invalid_argument("drag: path must have shape (steps, len(ids), 4, 4)");
                const size_t steps = static_cast<size_t>(path.shape(0)), n = static_cast<size_t>(path.shape(1));
                std::vector<Xform> x(steps * n);
                for (size_t i = 0; i < steps * n; ++i) x[i] = Xform::from_matrix4(path.data() + 16 * i);
                const py::ssize_t ns = static_cast<py::ssize_t>(steps);
                py::array_t<double> t(ns);
                py::array_t<u32> evaluated(ns), skipped(ns), found(ns), total(ns);
                py::array_t<u64> tri_tests(ns);
                {
                    py::gil_scoped_release nogil;
                    for (size_t k = 0; k < steps; ++k) {
                        const auto t0 = std::chrono::steady_clock::now();
                        const Stats st = s.move(ids.data(), x.data() + k * n, n, o, rigid_group);
                        const auto t1 = std::chrono::steady_clock::now();
                        t.mutable_data()[k] = std::chrono::duration<double>(t1 - t0).count();
                        evaluated.mutable_data()[k] = static_cast<u32>(st.evaluated);
                        skipped.mutable_data()[k] = static_cast<u32>(st.skipped);
                        found.mutable_data()[k] = static_cast<u32>(st.clashes);
                        total.mutable_data()[k] = static_cast<u32>(s.num_clashes());
                        tri_tests.mutable_data()[k] = st.tri_tests;
                    }
                }
                py::dict d;
                d["seconds"] = t;
                d["evaluated"] = evaluated;
                d["skipped"] = skipped;
                d["found"] = found;
                d["total_clashes"] = total;
                d["tri_tests"] = tri_tests;
                return d;
            },
            py::arg("ids"), py::arg("path"), py::arg("options") = Options(), py::arg("rigid_group") = false)
        .def(
            "sweep",
            [](Scene& s, const arr_u& ids, const arr_d& xf, const Options& o, bool first_only, double tol, double sample_step,
               u32 max_samples, u32 max_steps) {
                const std::vector<Xform> x = xfs_from(xf);
                if (static_cast<size_t>(ids.size()) != x.size()) throw std::invalid_argument("sweep: ids and transforms differ in length");
                SweepOptions so;
                so.first_only = first_only;
                so.tol = tol;
                so.sample_step = sample_step;
                so.max_samples = max_samples;
                so.max_steps = max_steps;
                SweepResult r;
                {
                    py::gil_scoped_release nogil;
                    r = s.sweep(ids.data(), x.data(), x.size(), o, so);
                }
                return sweep_dict(r);
            },
            py::arg("ids"), py::arg("xf"), py::arg("options") = Options(), py::arg("first_only") = true, py::arg("tol") = 1e-5,
            py::arg("sample_step") = 0.01, py::arg("max_samples") = 512u, py::arg("max_steps") = 4096u,
            "Continuous check of a planned motion (nothing is moved): how far along the screw path from the current\n"
            "placements to `xf` the objects can travel before a pair that is fine now reaches its limit.\n"
            "result['clear'] is True only when the whole path is proven: no event, no sampled pair, nothing in violation at the start.")
        .def("tolerance", [](const Scene& s, u32 id) {
            if (!s.alive(id)) throw std::invalid_argument("unknown instance");
            return s.tolerance(id);
        })
        .def(
            "rule_for",
            [](const Scene& s, u32 a, u32 b) -> py::object {
                if (a >= s.num_instances() || b >= s.num_instances()) throw std::invalid_argument("unknown instance id");
                double req = 0.0;
                Policy pol = Policy::Check;
                if (!s.rule_for(a, b, req, pol)) return py::none();
                return py::make_tuple(req, pol);
            },
            "(required distance, policy) for a pair of objects, or None if the pair is not checked.")
        .def("clashes", [](const Scene& s) { return clash_dict(s.clashes()); }, "Current violations as a dict of arrays.")
        .def(
            "candidates",
            [](Scene& s, const Options& o) {
                std::vector<Candidate> c;
                {
                    py::gil_scoped_release nogil;
                    c = s.candidates(o);
                }
                return candidate_arrays(c);
            },
            py::arg("options") = Options(), "Broad phase only: (a, b, required) for every pair that could violate its rule.")
        .def(
            "role_candidates",
            [](Scene& s, const std::vector<unsigned>& from, const std::vector<unsigned>& to, Options o) {
                const auto roles = class_roles(from, to);
                std::vector<Candidate> c;
                {
                    py::gil_scoped_release nogil;
                    c = s.candidates(o, &roles);
                }
                return candidate_arrays(c);
            },
            py::arg("classes_a"), py::arg("classes_b"), py::arg("options") = Options(),
            "Class-scoped broad phase. Same (a, b, required) arrays as candidates, with a < b.");

    m.def(
        "screw_pose", [](const arr_d& from, const arr_d& to, double t) { return mat4(screw_pose(xf_from(from), xf_from(to), t)); },
        py::arg("from_xf"), py::arg("to_xf"), py::arg("t"),
        "Pose at parameter t of the screw motion Scene.sweep() assumes between two placements (4x4).");
    m.def("hardware_threads", []() { return ThreadPool::acquire(0)->size(); });
#ifdef FABCLASH_HAS_CUDA
    m.attr("has_cuda") = true;
#else
    m.attr("has_cuda") = false;
#endif
}
