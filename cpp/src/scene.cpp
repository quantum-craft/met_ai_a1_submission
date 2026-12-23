#include "fabclash/scene.hpp"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "fabclash/meshquery.hpp"
#include "fabclash/parallel.hpp"

namespace fc {
namespace {

using Clock = std::chrono::steady_clock;
inline double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

inline u64 pair_key(u32 a, u32 b) { return (static_cast<u64>(a) << 32) | b; }
inline bool by_pair(const Clash& x, const Clash& y) { return pair_key(x.a, x.b) < pair_key(y.a, y.b); }

// A rigid-group move is accepted as rigid if no point deviates by more than kRigidTol
// from the common motion; the deviations are accumulated per object and the general
// path is taken once they could add up to kDriftCap (both far below eps_touch).
constexpr double kRigidTol = 1e-9;
constexpr double kDriftCap = 5e-8;

inline double box_dist2(const Box3d& a, const Box3d& b) {
    double d2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double g = std::max(a.lo[k] - b.hi[k], b.lo[k] - a.hi[k]);
        if (g > 0.0) d2 += g * g;
    }
    return d2;
}
inline bool box_overlap(const Box3d& a, const Box3d& b) {
    for (int k = 0; k < 3; ++k)
        if (a.lo[k] > b.hi[k] || b.lo[k] > a.hi[k]) return false;
    return true;
}

// Upper bound on the displacement of any point of the mesh between two placements:
// |centre displacement| + chord(rotation angle) * bounding radius.  The chord
// 2*sin(theta/2) is taken from the Frobenius norm of the difference of the rotation
// matrices, which stays accurate for tiny rotations (3 - trace would cancel).
double motion_bound(const Mesh& M, const Xform& from, const Xform& to) {
    double c0[3], c1[3];
    from.apply(M.sphere_c, c0);
    to.apply(M.sphere_c, c1);
    const double dc = std::sqrt((c1[0] - c0[0]) * (c1[0] - c0[0]) + (c1[1] - c0[1]) * (c1[1] - c0[1]) +
                                (c1[2] - c0[2]) * (c1[2] - c0[2]));
    double f2 = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double d = to.R[i][j] - from.R[i][j];
            f2 += d * d;
        }
    const double chord = std::sqrt(0.5 * f2);
    return (dc + chord * M.sphere_r) * (1.0 + 1e-12) + 1e-15;
}

// A^-1 * B: the placement of B seen from A's frame.
Xform rel_xf(const Xform& A, const Xform& B) {
    Xform X;
    const double d[3] = {B.t[0] - A.t[0], B.t[1] - A.t[1], B.t[2] - A.t[2]};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) X.R[i][j] = A.R[0][i] * B.R[0][j] + A.R[1][i] * B.R[1][j] + A.R[2][i] * B.R[2][j];
        X.t[i] = A.R[0][i] * d[0] + A.R[1][i] * d[1] + A.R[2][i] * d[2];
    }
    return X;
}

// Carry a world point along with an object whose placement changed from `from` to `to`.
void carry_point(const Xform& from, const Xform& to, double* p) {
    const double d[3] = {p[0] - from.t[0], p[1] - from.t[1], p[2] - from.t[2]};
    double l[3];
    for (int i = 0; i < 3; ++i) l[i] = from.R[0][i] * d[0] + from.R[1][i] * d[1] + from.R[2][i] * d[2];
    to.apply(l, p);
}

// Exact world box from the triangles themselves (reference path only).
Box3d exact_world_box(const Mesh& M, const Xform& X) {
    Box3d b;
    for (int k = 0; k < 3; ++k) {
        b.lo[k] = std::numeric_limits<double>::infinity();
        b.hi[k] = -std::numeric_limits<double>::infinity();
    }
    for (size_t i = 0; i < M.tri.size(); i += 3) {
        double w[3];
        X.apply(M.tri.data() + i, w);
        for (int k = 0; k < 3; ++k) {
            b.lo[k] = std::min(b.lo[k], w[k]);
            b.hi[k] = std::max(b.hi[k], w[k]);
        }
    }
    return b;
}

struct alignas(64) Acc {
    u64 visits = 0, tri_tests = 0, touching = 0, inside_tests = 0;
    double t_distance = 0, t_penetration = 0, t_inside = 0;
};

}  // namespace

Scene::Scene()
    : rule_clear_(static_cast<size_t>(kMaxClasses) * kMaxClasses, 0.0),
      rule_policy_(static_cast<size_t>(kMaxClasses) * kMaxClasses, static_cast<u8>(Policy::Check)),
      rule_zone_(static_cast<size_t>(kMaxClasses) * kMaxClasses, 0) {}

u32 Scene::add_mesh(std::shared_ptr<Mesh> mesh, bool principal_frame) {
    if (!mesh || mesh->num_tris == 0) throw std::invalid_argument("Scene::add_mesh: empty mesh");
    const bool reframe = principal_frame && mesh->obb_tight;
    meshes_.push_back(reframe ? principal_frame_copy(*mesh) : mesh);
    reframed_.push_back(reframe ? 1 : 0);
    user_meshes_.push_back(std::move(mesh));
    return static_cast<u32>(meshes_.size() - 1);
}

Xform Scene::internal_xf(u32 mesh, const Xform& xf) const {
    if (!reframed_[mesh]) return xf;
    const Mesh& U = *user_meshes_[mesh];  // x_user = transpose(obb_ax) * x_internal
    Xform X = xf;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) X.R[i][j] = xf.R[i][0] * U.obb_ax[j][0] + xf.R[i][1] * U.obb_ax[j][1] + xf.R[i][2] * U.obb_ax[j][2];
    return X;
}

// This object's share of the distance a pair with it can require (see pair_rule).  The
// broad phase tests fat box against fat box, so the two shares only have to add up to
// the requirement:  max(own clearance, half the largest rule of its class) + tolerance.
//   required(a, b) = max(rule(a, b), clr_a, clr_b) + tol_a + tol_b
//                 <= max(clr_a, m_a / 2) + max(clr_b, m_b / 2) + tol_a + tol_b
// because rule(a, b) <= m_a and rule(a, b) <= m_b.  Half the rule instead of the whole
// rule on both sides halves the reach of the long field distances (12 m around a lift).
// Rules of every policy count, not only the checked ones: set_pair_policy() can turn an
// ignored or contact-allowed class pair into a checked one, and that pair must then
// already be within reach of the broad phase.
double Scene::influence_of(const Instance& I) const {
    double m = 0.0;
    const size_t row = static_cast<size_t>(I.cls) * kMaxClasses;
    for (int c = 0; c < kMaxClasses; ++c) m = std::max(m, rule_clear_[row + c]);
    return std::max(I.clearance, 0.5 * m) + I.tol;
}

bool Scene::obb_apart(const Instance& A, const Instance& B, double need) {
    const double d[3] = {B.oc[0] - A.oc[0], B.oc[1] - A.oc[1], B.oc[2] - A.oc[2]};
    // Rounding: the axes are orthonormal to a few ulp and the extents were padded, so an
    // absolute slack proportional to the sizes involved covers everything.
    const double slack = 1e-11 * (std::fabs(d[0]) + std::fabs(d[1]) + std::fabs(d[2]) + A.oh[0] + A.oh[1] + A.oh[2] + B.oh[0] +
                                  B.oh[1] + B.oh[2]) + 1e-12;
    const double lim = need + slack;
    double C[3][3], aC[3][3], dA[3];
    for (int i = 0; i < 3; ++i) {
        dA[i] = d[0] * A.oax[i][0] + d[1] * A.oax[i][1] + d[2] * A.oax[i][2];
        for (int j = 0; j < 3; ++j) {
            C[i][j] = A.oax[i][0] * B.oax[j][0] + A.oax[i][1] * B.oax[j][1] + A.oax[i][2] * B.oax[j][2];
            aC[i][j] = std::fabs(C[i][j]);
        }
    }
    for (int i = 0; i < 3; ++i) {  // face axes of A
        const double rb = aC[i][0] * B.oh[0] + aC[i][1] * B.oh[1] + aC[i][2] * B.oh[2];
        if (std::fabs(dA[i]) - A.oh[i] - rb > lim) return true;
    }
    for (int j = 0; j < 3; ++j) {  // face axes of B
        const double ra = aC[0][j] * A.oh[0] + aC[1][j] * A.oh[1] + aC[2][j] * A.oh[2];
        const double dj = dA[0] * C[0][j] + dA[1] * C[1][j] + dA[2] * C[2][j];
        if (std::fabs(dj) - B.oh[j] - ra > lim) return true;
    }
    for (int i = 0; i < 3; ++i) {  // edge directions: A_i x B_j, of length sqrt(1 - C_ij^2)
        const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
        for (int j = 0; j < 3; ++j) {
            const double l2 = 1.0 - C[i][j] * C[i][j];
            if (l2 < 1e-6) continue;  // nearly parallel: the face axes already cover it
            const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
            const double ra = A.oh[i1] * aC[i2][j] + A.oh[i2] * aC[i1][j];
            const double rb = B.oh[j1] * aC[i][j2] + B.oh[j2] * aC[i][j1];
            const double g = std::fabs(dA[i2] * C[i1][j] - dA[i1] * C[i2][j]) - ra - rb;
            if (g > need * std::sqrt(l2) + slack) return true;
        }
    }
    return false;
}

void Scene::refresh_boxes(Instance& I, double touch) const {
    const Mesh& M = *meshes_[I.mesh];
    double c[3], h[3], wc[3];
    for (int k = 0; k < 3; ++k) {
        c[k] = 0.5 * (M.lo[k] + M.hi[k]);
        h[k] = 0.5 * (M.hi[k] - M.lo[k]);
    }
    I.xf.apply(c, wc);
    for (int i = 0; i < 3; ++i) {
        double r = std::fabs(I.xf.R[i][0]) * h[0] + std::fabs(I.xf.R[i][1]) * h[1] + std::fabs(I.xf.R[i][2]) * h[2];
        // Round outwards using the operands too, even when wc is nearly zero.
        r += 8.0 * DBL_EPSILON * (std::fabs(wc[i]) + r + M.max_abs + std::fabs(I.xf.t[i])) + 1e-12;
        I.box.lo[i] = wc[i] - r;
        I.box.hi[i] = wc[i] + r;
    }
    // The oriented box, carried into the world.
    I.xf.apply(M.obb_c, I.oc);
    bool aligned = true;
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k)
            I.oax[i][k] = I.xf.R[k][0] * M.obb_ax[i][0] + I.xf.R[k][1] * M.obb_ax[i][1] + I.xf.R[k][2] * M.obb_ax[i][2];
        I.oh[i] = M.obb_h[i] * (1.0 + 1e-12) + 8.0 * DBL_EPSILON * (M.max_abs + std::fabs(I.oc[0]) + std::fabs(I.oc[1]) + std::fabs(I.oc[2])) + 1e-12;
        if (std::max(std::fabs(I.xf.R[i][0]), std::max(std::fabs(I.xf.R[i][1]), std::fabs(I.xf.R[i][2]))) < 1.0 - 1e-12) aligned = false;
    }
    I.obb_test = M.obb_tight || !aligned;
    if (M.obb_tight) {
        // A diagonal asset under a rotation: the world box of its oriented box can be far
        // smaller than the world box of its local bounds.  Both enclose it; keep the overlap.
        for (int k = 0; k < 3; ++k) {
            const double r = std::fabs(I.oax[0][k]) * I.oh[0] + std::fabs(I.oax[1][k]) * I.oh[1] + std::fabs(I.oax[2][k]) * I.oh[2];
            I.box.lo[k] = std::max(I.box.lo[k], I.oc[k] - r);
            I.box.hi[k] = std::min(I.box.hi[k], I.oc[k] + r);
        }
    }
    for (int i = 0; i < 3; ++i) {
        I.fat.lo[i] = I.box.lo[i] - (I.influence + touch);
        I.fat.hi[i] = I.box.hi[i] + (I.influence + touch);
    }
}

void Scene::refresh_rules(double touch) {
    for (Instance& I : inst_) {
        if (!I.alive) continue;
        I.influence = influence_of(I);
        refresh_boxes(I, touch);
        tree_.update(I.proxy, I.fat);
    }
    rules_dirty_ = false;
    boxes_touch_ = touch;
}

u32 Scene::add_instance(u32 mesh, const Xform& xf, u16 cls, double clearance, u32 group, u32 zone, double tolerance) {
    if (mesh >= meshes_.size()) throw std::invalid_argument("Scene::add_instance: unknown mesh");
    if (cls >= kMaxClasses) throw std::invalid_argument("Scene::add_instance: class id out of range");
    if (!(clearance >= 0.0) || !std::isfinite(clearance)) throw std::invalid_argument("Scene::add_instance: bad clearance");
    if (!xf.usable()) throw std::invalid_argument("Scene::add_instance: the placement is not finite or out of range");
    if (!(tolerance >= 0.0) || !std::isfinite(tolerance)) throw std::invalid_argument("Scene::add_instance: bad tolerance");
    Instance I;
    I.tol = tolerance;
    I.mesh = mesh;
    I.group = group;
    I.zone = zone;
    I.cls = cls;
    I.clearance = clearance;
    I.user_xf = xf;
    I.xf = internal_xf(mesh, xf);
    I.influence = influence_of(I);
    if (boxes_touch_ < 0.0) boxes_touch_ = Options().eps_touch;
    refresh_boxes(I, boxes_touch_);
    const u32 id = static_cast<u32>(inst_.size());
    I.proxy = tree_.insert(I.fat, id);
    inst_.push_back(std::move(I));
    return id;
}

void Scene::set_rule(u16 ca, u16 cb, double clearance, Policy policy, bool same_zone_only) {
    if (ca >= kMaxClasses || cb >= kMaxClasses) throw std::invalid_argument("Scene::set_rule: class id out of range");
    if (!(clearance >= 0.0) || !std::isfinite(clearance)) throw std::invalid_argument("Scene::set_rule: bad clearance");
    const size_t i = static_cast<size_t>(ca) * kMaxClasses + cb, j = static_cast<size_t>(cb) * kMaxClasses + ca;
    rule_clear_[i] = rule_clear_[j] = clearance;
    rule_policy_[i] = rule_policy_[j] = static_cast<u8>(policy);
    rule_zone_[i] = rule_zone_[j] = same_zone_only ? 1 : 0;
    rules_dirty_ = true;
}

void Scene::set_pair_policy(u32 a, u32 b, Policy policy) {
    if (a == b || !alive(a) || !alive(b)) throw std::invalid_argument("Scene::set_pair_policy: bad pair");
    pair_policy_[pair_key(std::min(a, b), std::max(a, b))] = policy;
    inst_[a].paired = inst_[b].paired = true;
}

std::optional<Policy> Scene::pair_policy(u32 a, u32 b) const {
    if (a == b || !alive(a) || !alive(b)) throw std::invalid_argument("Scene::pair_policy: bad pair");
    const auto it = pair_policy_.find(pair_key(std::min(a, b), std::max(a, b)));
    if (it == pair_policy_.end()) return std::nullopt;
    return it->second;
}

void Scene::clear_pair_policy(u32 a, u32 b) {
    if (a == b || !alive(a) || !alive(b)) throw std::invalid_argument("Scene::clear_pair_policy: bad pair");
    // paired is a lookup hint. Other named contacts on these objects may still exist.
    // influence_of already covers all class policies, so no tree update is needed.
    pair_policy_.erase(pair_key(std::min(a, b), std::max(a, b)));
}

std::tuple<double, Policy, bool> Scene::class_rule(u16 ca, u16 cb) const {
    if (ca >= kMaxClasses || cb >= kMaxClasses) throw std::invalid_argument("Scene::class_rule: class id out of range");
    const size_t i = static_cast<size_t>(ca) * kMaxClasses + cb;
    return {rule_clear_[i], static_cast<Policy>(rule_policy_[i]), rule_zone_[i] != 0};
}

u64 Scene::num_world_triangles() const {
    u64 n = 0;
    for (const Instance& I : inst_)
        if (I.alive) n += meshes_[I.mesh]->num_tris;
    return n;
}

u32 Scene::insert(u32 mesh, const Xform& xf, u16 cls, double clearance, u32 group, u32 zone, const Options& o, Stats* st,
                  double tolerance) {
    o.validate();
    const u32 id = add_instance(mesh, xf, cls, clearance, group, zone, tolerance);
    // A move to where it already is: forgets nothing, and evaluates every pair it forms.
    const Xform at = xf;
    const Stats s = move(&id, &at, 1, o, false);
    if (st) *st = s;
    return id;
}

void Scene::remove_instance(u32 id) {
    if (id >= inst_.size() || !inst_[id].alive) throw std::invalid_argument("Scene::remove_instance: unknown or already removed instance");
    Instance& I = inst_[id];
    for (const u32 p : I.partners) {
        clashes_.erase(pair_key(std::min(id, p), std::max(id, p)));
        auto& Q = inst_[p].partners;
        const auto it = std::find(Q.begin(), Q.end(), id);
        if (it != Q.end()) {
            *it = Q.back();
            Q.pop_back();
        }
    }
    // Neighbours may still hold a cache entry for this object; it is dropped the next
    // time they move, because the cache is rebuilt from what the tree returns.
    std::vector<u32>().swap(I.partners);
    std::vector<CacheItem>().swap(I.cache);
    tree_.remove(I.proxy);
    I.proxy = -1;
    I.alive = false;
}

bool Scene::pair_rule(u32 a, u32 b, double& required, Policy& policy) const {
    const Instance& A = inst_[a];
    const Instance& B = inst_[b];
    if (A.group != 0 && A.group == B.group) return false;
    const size_t r = static_cast<size_t>(A.cls) * kMaxClasses + B.cls;
    Policy p = static_cast<Policy>(rule_policy_[r]);
    bool named = false;  // the policy was set for this one pair of objects
    if (A.paired && B.paired) {
        const auto it = pair_policy_.find(pair_key(std::min(a, b), std::max(a, b)));
        if (it != pair_policy_.end()) {
            p = it->second;
            named = true;
        }
    }
    if (p == Policy::Ignore) return false;
    policy = p;
    // With protected margins a class rule that allows contact does not waive an object's
    // own clearance or tolerance: any pipe may not come up to an instrument just because
    // pipes may touch instruments.  A contact declared for one named pair does waive them
    // (the instrument's own lines, its work area, the slab it stands on).
    if (p == Policy::AllowContact && (!protect_margins_ || named)) {
        required = 0.0;
        return true;
    }
    required = std::max(rule_clear_[r], std::max(A.clearance, B.clearance));
    // An access clearance does not reach into another zone; collision is still checked.
    if (rule_zone_[r] && A.zone != 0 && B.zone != 0 && A.zone != B.zone) required = 0.0;
    // Where the real surfaces may lie: the models can each be off by their tolerance.
    required += A.tol + B.tol;
    if (protect_margins_ && policy == Policy::AllowContact && required > 0.0) policy = Policy::Check;
    return true;
}

// The single place where a pair of objects gets its verdict.  Shared by the static
// path, the dynamic path and (with brute = true) the reference path.
void Scene::eval_pair(const Candidate& c, const Options& o, bool dynamic, bool brute, EvalOut& out, bool known_apart) const {
    const Instance& A = inst_[c.a];
    const Instance& B = inst_[c.b];
    const Mesh& MA = *meshes_[A.mesh];
    const Mesh& MB = *meshes_[B.mesh];
    const double touch = o.eps_touch;
    const double need = violation_distance(c.required, o);  // a triangle pair this close is a violation
    // On the dynamic path the search reaches a little farther than needed: the extra
    // distance it certifies is what later lets move() skip this pair without any work.
    const double guard = relative_guard(MA, A.xf, MB, B.xf, o);
    const double search = need + guard + (dynamic && o.use_cache ? o.cache_margin : 0.0);

    out = EvalOut{};
    Clash& cl = out.clash;
    cl.a = c.a;
    cl.b = c.b;
    cl.required = c.required;

    PairAnswer ans;
    bool touching = false;
    const auto tq0 = Clock::now();
    auto count = [&](const PairAnswer& r) {
        out.visits += r.visits;
        out.tri_tests += r.tri_tests;
    };
    bool yes_no = o.any_hit;
    if (known_apart) {
        // nothing to measure: `ans` stays empty and only containment is examined below
    } else if (brute) {
        ans = pair_distance_brute(MA, A.xf, MB, B.xf, touch);
        touching = ans.dist <= touch;
    } else if (!yes_no) {
        ans = pair_distance(MA, A.xf, MB, B.xf, search, touch, c.seed_ta, c.seed_tb, o.max_visits, true, o.eps_clear, need);
        count(ans);
        // Out of budget while measuring: settle for the yes/no answer, which is far cheaper
        // (it stops at the first triangle pair that is too close) and still a proof.
        if (ans.incomplete) yes_no = true;
        else touching = ans.ta != kNoTri && ans.dist <= touch;
    }
    if (!known_apart && !brute && yes_no) {
        ans = pair_distance(MA, A.xf, MB, B.xf, search, need, c.seed_ta, c.seed_tb, o.max_visits, true);
        count(ans);
        if (!ans.incomplete && ans.ta != kNoTri && ans.dist <= need) {
            if (ans.dist <= touch) {
                touching = true;
            } else if (need > touch) {
                // A clearance violation is certain; one more any-hit query tells whether they also touch.
                const PairAnswer t = pair_distance(MA, A.xf, MB, B.xf, touch, touch, kNoTri, kNoTri, o.max_visits, true);
                count(t);
                if (t.incomplete) {
                    ans.incomplete = true;
                } else if (t.within) {
                    touching = true;
                    ans = t;
                }
            }
        }
    }
    out.ta = ans.ta;
    out.tb = ans.ta == kNoTri ? kNoTri : ans.tb;
    const auto tq1 = Clock::now();
    out.t_distance = static_cast<float>(secs(tq0, tq1));

    auto fill = [&](Status s, bool exact) {
        const bool any = ans.ta != kNoTri;
        out.is_clash = true;
        cl.status = s;
        cl.exact = exact;
        cl.distance = any ? ans.dist : std::numeric_limits<double>::infinity();
        for (int k = 0; k < 3; ++k) {
            cl.pa[k] = ans.pa[k];
            cl.pb[k] = ans.pb[k];
        }
        cl.ta = any ? MA.tri_id[ans.ta] : kNoTri;
        cl.tb = any ? MB.tri_id[ans.tb] : kNoTri;
    };

    if (ans.incomplete) {  // no proof either way: fail safe
        fill(Status::Unknown, false);
        return;
    }

    if (touching) {
        bool hard = false;
        out.touching = true;
        if (o.classify || c.policy == Policy::AllowContact) hard = penetration_exceeds(MA, A.xf, MB, B.xf, touch, o.eps_depth);
        out.t_penetration = static_cast<float>(secs(tq1, Clock::now()));
        if (c.policy == Policy::AllowContact && !hard) return;  // legitimate resting contact
        fill(hard ? Status::Hard : Status::Contact, ans.exact);
        return;
    }

    // The surfaces do not touch.  One solid may still sit inside the other.
    if (brute || box_overlap(A.box, B.box)) {
        out.inside_test = true;
        const int in_a = contains_component(MA, A.xf, MB, B.xf);
        const int in_b = in_a == 1 ? 0 : contains_component(MB, B.xf, MA, A.xf);
        out.t_inside = static_cast<float>(secs(tq1, Clock::now()));
        if (in_a == 1 || in_b == 1) {
            if (!brute && !ans.exact) {  // collect surface witnesses even outside the initial search radius
                ans = pair_distance(MA, A.xf, MB, B.xf, 1e150, touch, kNoTri, kNoTri, 0, true, o.eps_clear);
                count(ans);
            }
            fill(Status::Contained, ans.exact);
            return;
        }
        if (in_a < 0 || in_b < 0) {
            fill(Status::Unknown, false);
            return;
        }
    }

    if (ans.ta != kNoTri && ans.dist <= need) {
        fill(Status::Clearance, ans.exact);
        return;
    }
    out.lower = brute ? ans.dist : ans.lower;  // clear, and at least this far apart
    if (!known_apart && guard > 0.0) {
        out.lower = std::max(0.0, out.lower - guard);
        if (out.lower <= need) fill(Status::Unknown, false);
    }
}

void Options::validate() const {
    for (double v : {eps_touch, eps_clear, eps_depth, cache_margin})
        if (!std::isfinite(v) || v < 0.0)
            throw std::invalid_argument("tolerances and cache_margin must be finite and nonnegative");
    if (threads < 0) throw std::invalid_argument("threads must be nonnegative");
}

// Direction selection affects performance only. Find a frequently sampled
// diagonal run; use a perpendicular slab with an outward rounding allowance.
// The OBB already encloses all source triangles, including reframed assets.
bool Scene::prepare_projection(double touch) {
    if (tree_.projected()) return true;
    if (tree_.size() < 16) return false;
    int p = 0, q = 1;
    double x = 0.0, y = 0.0, best = 0.0;
    const size_t stride = std::max<size_t>(1, inst_.size()/128);
    for (size_t index = 0; index < inst_.size(); index += stride) {
        const Instance& a = inst_[index];
        if (!a.alive || !a.obb_test) continue;
        const int k = static_cast<int>(std::max_element(a.oh,a.oh+3)-a.oh);
        const double minor = std::max(a.oh[(k+1)%3],a.oh[(k+2)%3]);
        if (!(a.oh[k] > 8.0*minor)) continue;
        for (int j=0;j<3;++j) {
            const int l=(j+1)%3;
            const double u=a.oax[k][j], v=a.oax[k][l];
            const double score=std::min(std::fabs(u),std::fabs(v))*a.oh[k]/(minor+a.influence+touch+1e-12);
            if (score > 3.0 && score > best) {
                best=score; p=j; q=l;
                const double norm=std::hypot(u,v);
                x=-v/norm; y=u/norm;
            }
        }
    }
    if (best == 0.0) return false;
    tree_.project([&](u32 id) {
        const Instance& a=inst_[id];
        const double center=x*a.oc[p]+y*a.oc[q];
        double r=a.influence+touch;
        double scale=std::fabs(a.oc[p])+std::fabs(a.oc[q])+r+meshes_[a.mesh]->max_abs;
        for (int k=0;k<3;++k) {
            r+=a.oh[k]*std::fabs(x*a.oax[k][p]+y*a.oax[k][q]);
            scale+=a.oh[k];
        }
        r+=128.0*DBL_EPSILON*scale+1e-10;
        return DynamicTree::Span{center-r,center+r};
    });
    return true;
}

std::vector<Candidate> Scene::candidates(const Options& o, const Roles* roles) {
    o.validate();
    if (rules_dirty_ || boxes_touch_ != o.eps_touch) refresh_rules(o.eps_touch);
    const bool projected = o.use_obb && o.use_projection && prepare_projection(o.eps_touch);
    auto pool = ThreadPool::acquire(o.threads);
    std::vector<std::vector<Candidate>> local(static_cast<size_t>(pool->size()));
    pool->parallel_for(inst_.size(), 64, [&](int w, size_t i) {
        const Instance& A = inst_[i];
        if (!A.alive || (roles && !roles->from[A.cls])) return;
        auto& out = local[static_cast<size_t>(w)];
        tree_.query(A.fat, [&](u32 j) {
            // In a one-sided query a building can have a smaller id than the only
            // equipment that will visit it. De-duplicate only if both directions run.
            if (roles) {
                const auto cls = inst_[j].cls;
                if (i == j || !roles->to[cls]) return;
                if (j < i && roles->from[cls] && roles->to[A.cls]) return;
            } else if (j <= i) {
                return;
            }
            Candidate c;
            c.a = std::min(static_cast<u32>(i), j);
            c.b = std::max(static_cast<u32>(i), j);
            if (!pair_rule(c.a, c.b, c.required, c.policy)) return;
            const double need = violation_distance(c.required, o);
            if (box_dist2(A.box, inst_[j].box) > need * need) return;
            if (o.use_obb && (A.obb_test || inst_[j].obb_test) && obb_apart(inst_[c.a], inst_[c.b], need)) return;
            out.push_back(c);
        }, projected ? A.proxy : DynamicTree::kNull);
    });
    size_t total = 0;
    for (const auto& v : local) total += v.size();
    std::vector<Candidate> all;
    all.reserve(total);
    for (const auto& v : local) all.insert(all.end(), v.begin(), v.end());
    // Heaviest pairs first, so a single expensive pair cannot end up alone at the tail
    // of the parallel loop.  A partition is enough; a full sort would cost more than it saves.
    auto weight = [&](const Candidate& c) {
        return static_cast<double>(meshes_[inst_[c.a].mesh]->num_tris) * static_cast<double>(meshes_[inst_[c.b].mesh]->num_tris);
    };
    if (all.size() > 64) {
        double mean = 0.0;
        for (const auto& c : all) mean += weight(c);
        mean /= static_cast<double>(all.size());
        std::partition(all.begin(), all.end(), [&](const Candidate& c) { return weight(c) > 8.0 * mean; });
    }
    return all;
}

bool Scene::evaluate(const Candidate& c, const Options& o, Clash& out) const {
    o.validate();
    EvalOut e;
    eval_pair(c, o, false, false, e);
    out = e.clash;
    return e.is_clash;
}

void Scene::record(const Clash& c) {
    clashes_[pair_key(c.a, c.b)] = c;
    inst_[c.a].partners.push_back(c.b);
    inst_[c.b].partners.push_back(c.a);
}

void Scene::install(std::vector<Clash>&& found) {
    clashes_.clear();
    for (Instance& I : inst_) {
        I.partners.clear();
        I.drift = 0.0;
    }
    clashes_.reserve(found.size() * 2);
    for (const Clash& c : found) record(c);
}

Stats Scene::check_all(const Options& o) {
    return scan(o, nullptr, nullptr);
}

Stats Scene::check_roles(const Options& o, const Roles& roles, std::vector<Clash>& results) {
    return scan(o, &roles, &results);
}

Stats Scene::scan(const Options& o, const Roles* roles, std::vector<Clash>* results) {
    Stats st;
    const auto t0 = Clock::now();
    const std::vector<Candidate> cands = candidates(o, roles);
    const auto t1 = Clock::now();

    auto pool = ThreadPool::acquire(o.threads);
    const size_t nt = static_cast<size_t>(pool->size());
    std::vector<std::vector<Clash>> found(nt);
    std::vector<Acc> acc(nt);
    st.projected = o.use_projection && o.use_obb && tree_.projected();
    // Only re-use a positive clearance violation of disjoint world boxes.
    // Never propagate a negative result, penetration decision or Unknown.
    // The hash merely selects a slot; require exactly equal relative poses.
    struct Slot { bool valid=false; Clash hit; };
    const size_t slots = o.reuse_clearance && cands.size()>=32 ? 256 : 0;
    std::vector<std::vector<Slot>> caches(nt, std::vector<Slot>(slots));
    std::vector<u64> reused(nt,0);
    pool->parallel_for(cands.size(), 4, [&](int w, size_t k) {
        EvalOut e;
        const auto& c = cands[k];
        const auto& A = inst_[c.a];
        const auto& B = inst_[c.b];
        Slot* save = nullptr;
        if (slots && c.policy == Policy::Check && c.required>o.eps_touch && !box_overlap(A.box,B.box)) {
            size_t hash = pair_key(A.mesh,B.mesh);
            for (int j=0;j<3;++j)
                hash = 16777619u*hash ^ std::hash<double>{}(B.xf.t[j]-A.xf.t[j]);
            save = &caches[w][(hash ^ (hash >> 16)) % slots];
            const Clash& v = save->hit;
            if (save->valid && v.required == c.required) {
                const auto& X=inst_[v.a]; const auto& Y=inst_[v.b];
                bool same = A.mesh==X.mesh && B.mesh==Y.mesh &&
                    !std::memcmp(A.xf.R,X.xf.R,sizeof(A.xf.R)) && !std::memcmp(B.xf.R,Y.xf.R,sizeof(B.xf.R));
                // TwoDiff tail protects against aliasing a tiny gap at a large offset.
                auto difference = [](double b,double a) {
                    const double d=b-a, t=b-d;
                    return std::make_pair(d,(b-(d+t))+(t-a));
                };
                for (int j=0;same && j<3;++j)
                    same=difference(B.xf.t[j],A.xf.t[j])==difference(Y.xf.t[j],X.xf.t[j]);
                if (same) {
                    Clash hit=v; hit.a=c.a; hit.b=c.b;
                    for (int j=0;j<3;++j) {
                        hit.pa[j]=(v.pa[j]-X.xf.t[j])+A.xf.t[j];
                        hit.pb[j]=(v.pb[j]-Y.xf.t[j])+B.xf.t[j];
                    }
                    found[w].push_back(hit);
                    ++reused[w];
                    return;
                }
            }
        }
        eval_pair(c, o, false, false, e);
        if (save && e.is_clash && e.clash.status==Status::Clearance && e.clash.exact)
            *save = {true,e.clash};
        Acc& a = acc[static_cast<size_t>(w)];
        a.visits += e.visits;
        a.tri_tests += e.tri_tests;
        a.touching += e.touching;
        a.inside_tests += e.inside_test;
        a.t_distance += e.t_distance;
        a.t_penetration += e.t_penetration;
        a.t_inside += e.t_inside;
        if (e.is_clash) found[static_cast<size_t>(w)].push_back(e.clash);
    });
    std::vector<Clash> all;
    for (auto& v : found) all.insert(all.end(), v.begin(), v.end());
    for (const Acc& a : acc) {
        st.visits += a.visits;
        st.tri_tests += a.tri_tests;
        st.touching += a.touching;
        st.inside_tests += a.inside_tests;
        st.t_distance += a.t_distance;
        st.t_penetration += a.t_penetration;
        st.t_inside += a.t_inside;
    }
    for (auto count : reused) st.reused += count;
    st.candidates = cands.size();
    st.evaluated = cands.size() - st.reused;
    st.clashes = all.size();
    if (results) {
        std::sort(all.begin(), all.end(), by_pair);
        *results = std::move(all);
    } else {
        install(std::move(all));
    }
    const auto t2 = Clock::now();
    st.t_broad = secs(t0, t1);
    st.t_narrow = secs(t1, t2);
    st.t_total = secs(t0, t2);
    return st;
}

std::vector<FilterPair> Scene::filter_pairs(const std::vector<Candidate>& cands, const Options& o) const {
    o.validate();
    std::vector<FilterPair> fp(cands.size());
    auto up = [](double x) {  // to float, rounding towards +infinity
        float f = static_cast<float>(x);
        if (static_cast<double>(f) < x) f = std::nextafterf(f, std::numeric_limits<float>::infinity());
        return f;
    };
    ThreadPool::acquire(o.threads)->parallel_for(cands.size(), 256, [&](int, size_t k) {
        const Candidate& c = cands[k];
        const Instance& A = inst_[c.a];
        const Instance& B = inst_[c.b];
        const Mesh& MA = *meshes_[A.mesh];
        const Mesh& MB = *meshes_[B.mesh];
        const RelXf<double> X = make_rel<double>(A.xf, B.xf);
        FilterPair& p = fp[k];
        p.mesh_a = A.mesh;
        p.mesh_b = B.mesh;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) p.R[3 * i + j] = static_cast<float>(X.R[i][j]);
            p.t[i] = static_cast<float>(X.t[i]);
        }
        // coordinate magnitude in A's frame: A itself, and B rotated and shifted
        const double m = MA.max_abs + 1.7320508075688772 * MB.max_abs + std::fabs(X.t[0]) + std::fabs(X.t[1]) + std::fabs(X.t[2]);
        p.dmax = up(violation_distance(c.required, o) + filter_band(m));
        p.slack = up(filter_slack(m));
    });
    return fp;
}

Stats Scene::check_all_filtered(const Options& o, const PairFilter& filter, FilterStats* fs) {
    Stats st;
    const auto t0 = Clock::now();
    o.validate();
    for (auto& m : meshes_) m->ensure_float();
    const std::vector<Candidate> cands = candidates(o);
    const auto t1 = Clock::now();
    const std::vector<FilterPair> fp = filter_pairs(cands, o);
    const auto t2 = Clock::now();
    std::vector<u8> flags(cands.size(), static_cast<u8>(kFilterUnknown));
    filter(fp, flags);
    if (flags.size() != cands.size()) throw std::logic_error("Scene::check_all_filtered: the filter changed the number of flags");
    const auto t3 = Clock::now();

    auto pool = ThreadPool::acquire(o.threads);
    const size_t nt = static_cast<size_t>(pool->size());
    std::vector<std::vector<Clash>> found(nt);
    std::vector<Acc> acc(nt);
    pool->parallel_for(cands.size(), 4, [&](int w, size_t k) {
        EvalOut e;
        eval_pair(cands[k], o, false, false, e, flags[k] == kFilterClear);
        Acc& a = acc[static_cast<size_t>(w)];
        a.visits += e.visits;
        a.tri_tests += e.tri_tests;
        a.touching += e.touching;
        a.inside_tests += e.inside_test;
        a.t_distance += e.t_distance;
        a.t_penetration += e.t_penetration;
        a.t_inside += e.t_inside;
        if (e.is_clash) found[static_cast<size_t>(w)].push_back(e.clash);
    });
    std::vector<Clash> all;
    for (auto& v : found) all.insert(all.end(), v.begin(), v.end());
    for (const Acc& a : acc) {
        st.visits += a.visits;
        st.tri_tests += a.tri_tests;
        st.touching += a.touching;
        st.inside_tests += a.inside_tests;
        st.t_distance += a.t_distance;
        st.t_penetration += a.t_penetration;
        st.t_inside += a.t_inside;
    }
    st.candidates = cands.size();
    st.clashes = all.size();
    install(std::move(all));
    const auto t4 = Clock::now();
    u64 nclear = 0, nnear = 0, nunk = 0;
    for (const u8 f : flags) {
        nclear += f == kFilterClear;
        nnear += f == kFilterNear;
        nunk += f == kFilterUnknown;
    }
    st.evaluated = nnear + nunk;
    st.t_broad = secs(t0, t1);
    st.t_narrow = secs(t3, t4);
    st.t_total = secs(t0, t4);
    if (fs) {
        fs->pairs = cands.size();
        fs->clear = nclear;
        fs->near = nnear;
        fs->unknown = nunk;
        fs->t_prepare = secs(t1, t2);
        fs->t_filter = secs(t2, t3);
    }
    return st;
}

Stats Scene::move(const u32* ids, const Xform* xfs, size_t n, const Options& o, bool rigid_group) {
    o.validate();
    Stats st;
    const auto t0 = Clock::now();
    if (rules_dirty_ || boxes_touch_ != o.eps_touch) refresh_rules(o.eps_touch);
    if (moved_stamp_.size() < inst_.size()) {
        moved_stamp_.resize(inst_.size(), 0u);
        moved_slot_.resize(inst_.size(), 0u);
    }
    if (++stamp_ == 0) {  // wrapped: reset
        std::fill(moved_stamp_.begin(), moved_stamp_.end(), 0u);
        stamp_ = 1;
    }
    const double touch = o.eps_touch;

    // 0. Validate before anything is changed.
    const Xform* const user_xfs = xfs;
    for (size_t k = 0; k < n; ++k) {
        const u32 id = ids[k];
        if (id >= inst_.size() || !inst_[id].alive) throw std::invalid_argument("Scene::move: unknown or removed instance id");
        if (moved_stamp_[id] == stamp_) throw std::invalid_argument("Scene::move: duplicate instance id");
        if (!xfs[k].usable()) throw std::invalid_argument("Scene::move: a placement is not finite or out of range");
        moved_stamp_[id] = stamp_;
        moved_slot_[id] = static_cast<u32>(k);
    }
    // From here on `xfs` are placements of the assets as the engine holds them.
    std::vector<Xform> reframed_xfs;
    for (size_t k = 0; k < n; ++k)
        if (reframed_[inst_[ids[k]].mesh]) {
            if (reframed_xfs.empty()) reframed_xfs.assign(user_xfs, user_xfs + n);
            reframed_xfs[k] = internal_xf(inst_[ids[k]].mesh, user_xfs[k]);
        }
    if (!reframed_xfs.empty()) xfs = reframed_xfs.data();
    // A rigid-group move keeps the results among the moved objects, so the claim that
    // their relative placement is unchanged is verified here, not trusted.
    if (n < 2) rigid_group = false;
    if (rigid_group) {
        std::vector<double> dev(n, 0.0);
        const Xform& old0 = inst_[ids[0]].xf;
        for (size_t k = 1; k < n && rigid_group; ++k) {
            const Instance& I = inst_[ids[k]];
            dev[k] = motion_bound(*meshes_[I.mesh], rel_xf(old0, I.xf), rel_xf(xfs[0], xfs[k]));
            if (dev[k] > kRigidTol || I.drift + dev[k] > kDriftCap) rigid_group = false;
        }
        if (rigid_group)
            for (size_t k = 1; k < n; ++k) inst_[ids[k]].drift += dev[k];
    }
    if (!rigid_group)
        for (size_t k = 0; k < n; ++k) inst_[ids[k]].drift = 0.0;  // every pair of theirs is refreshed below

    // 1. Apply the placements; one O(log N) tree update per moved object.
    std::vector<Xform> old;
    if (rigid_group) old.resize(n);
    for (size_t k = 0; k < n; ++k) {
        Instance& I = inst_[ids[k]];
        I.odo += motion_bound(*meshes_[I.mesh], I.xf, xfs[k]);
        if (rigid_group) old[k] = I.xf;
        I.xf = xfs[k];
        I.user_xf = user_xfs[k];
        ++I.version;
        refresh_boxes(I, touch);
        tree_.update(I.proxy, I.fat);
    }

    // 2. Forget every recorded violation that involves a moved object.
    for (size_t k = 0; k < n; ++k) {
        const u32 id = ids[k];
        auto& P = inst_[id].partners;
        size_t keep = 0;
        for (const u32 p : P) {
            const bool p_moved = moved_stamp_[p] == stamp_;
            if (rigid_group && p_moved) {  // relative placement unchanged: the record stays valid
                P[keep++] = p;
                if (id < p) {  // its witness points travel with the objects
                    const auto it = clashes_.find(pair_key(id, p));
                    if (it != clashes_.end()) {
                        carry_point(old[k], inst_[id].xf, it->second.pa);
                        carry_point(old[moved_slot_[p]], inst_[p].xf, it->second.pb);
                    }
                }
                continue;
            }
            clashes_.erase(pair_key(std::min(id, p), std::max(id, p)));
            if (!p_moved) {
                auto& Q = inst_[p].partners;
                const auto it = std::find(Q.begin(), Q.end(), id);
                if (it != Q.end()) {
                    *it = Q.back();
                    Q.pop_back();
                }
            }
        }
        P.resize(keep);
    }

    // 3. Broad phase for the moved objects only, then the motion-bound cache: a pair
    // that was D apart cannot be closer than D minus what both objects have travelled
    // since, so it can be declared clear without touching any geometry.
    std::vector<Candidate> work;
    struct Near {
        u32 j;
        double required;
        Policy policy;
    };
    std::vector<Near> near;
    std::vector<CacheItem> fresh;
    for (size_t k = 0; k < n; ++k) {
        const u32 id = ids[k];
        Instance& I = inst_[id];
        near.clear();
        tree_.query(I.fat, [&](u32 j) {
            if (j == id) return;
            if (moved_stamp_[j] == stamp_ && (rigid_group || j < id)) return;  // kept, or handled once from the lower id
            Near c;
            if (!pair_rule(std::min(id, j), std::max(id, j), c.required, c.policy)) return;
            const double need = violation_distance(c.required, o);
            if (box_dist2(I.box, inst_[j].box) > need * need) return;
            if (o.use_obb && (I.obb_test || inst_[j].obb_test) && obb_apart(I, inst_[j], need)) return;
            c.j = j;
            near.push_back(c);
        });
        std::sort(near.begin(), near.end(), [](const Near& x, const Near& y) { return x.j < y.j; });
        fresh.clear();
        fresh.reserve(near.size());
        size_t ci = 0;
        for (const Near& c : near) {
            ++st.candidates;
            while (ci < I.cache.size() && I.cache[ci].partner < c.j) ++ci;
            const CacheItem* prev = (ci < I.cache.size() && I.cache[ci].partner == c.j) ? &I.cache[ci] : nullptr;
            const double need = violation_distance(c.required, o);
            if (o.use_cache && prev && prev->lb > 0.0) {
                const double travelled = (I.odo - prev->odo_self) + (inst_[c.j].odo - prev->odo_partner);
                if (prev->lb - travelled > need + 1e-9) {
                    fresh.push_back(*prev);  // keep the original bound and odometer readings
                    ++st.skipped;
                    continue;
                }
            }
            Candidate w;
            w.a = std::min(id, c.j);
            w.b = std::max(id, c.j);
            w.required = c.required;
            w.policy = c.policy;
            if (o.use_cache && prev) {
                w.seed_ta = prev->ta;
                w.seed_tb = prev->tb;
            }
            w.owner = id;
            w.slot = static_cast<u32>(fresh.size());
            work.push_back(w);
            fresh.push_back(CacheItem{c.j, kNoTri, kNoTri, 0.0, I.odo, inst_[c.j].odo});
        }
        I.cache.swap(fresh);
    }
    const auto t1 = Clock::now();

    // 4. Narrow phase for what is left.
    std::vector<EvalOut> outs(work.size());
    if (work.size() >= o.parallel_min && o.threads != 1) {
        ThreadPool::acquire(o.threads)->parallel_for(work.size(), 1, [&](int, size_t i) { eval_pair(work[i], o, true, false, outs[i]); });
    } else {
        for (size_t i = 0; i < work.size(); ++i) eval_pair(work[i], o, true, false, outs[i]);
    }

    // 5. Commit results and refresh the cache entries.
    for (size_t i = 0; i < work.size(); ++i) {
        const Candidate& c = work[i];
        const EvalOut& e = outs[i];
        st.visits += e.visits;
        st.tri_tests += e.tri_tests;
        st.touching += e.touching;
        st.inside_tests += e.inside_test;
        st.t_distance += e.t_distance;
        st.t_penetration += e.t_penetration;
        st.t_inside += e.t_inside;
        CacheItem& item = inst_[c.owner].cache[c.slot];
        item.ta = e.ta;
        item.tb = e.tb;
        item.lb = e.is_clash ? 0.0 : e.lower;
        if (e.is_clash) {
            record(e.clash);
            ++st.clashes;
        }
    }
    st.evaluated = work.size();
    const auto t2 = Clock::now();
    st.t_broad = secs(t0, t1);
    st.t_narrow = secs(t1, t2);
    st.t_total = secs(t0, t2);
    return st;
}

std::vector<Clash> Scene::clashes() const {
    std::vector<Clash> v;
    v.reserve(clashes_.size());
    for (const auto& kv : clashes_) v.push_back(kv.second);
    std::sort(v.begin(), v.end(), by_pair);
    return v;
}

std::vector<Clash> Scene::check_all_reference(const Options& o) const {
    o.validate();
    const size_t n = inst_.size();
    std::vector<Box3d> boxes(n);
    for (size_t i = 0; i < n; ++i)
        if (inst_[i].alive) boxes[i] = exact_world_box(*meshes_[inst_[i].mesh], inst_[i].xf);
    std::vector<Candidate> pairs;
    for (u32 a = 0; a < n; ++a)
        for (u32 b = a + 1; b < n; ++b) {
            Candidate c;
            if (!inst_[a].alive || !inst_[b].alive) continue;
            if (!pair_rule(a, b, c.required, c.policy)) continue;
            // Only a cheap pre-filter on boxes computed from the vertices themselves, with
            // a margin so that rounding in the box cannot decide anything.
            const double need = violation_distance(c.required, o) + 1e-6;
            if (box_dist2(boxes[a], boxes[b]) > need * need) continue;
            c.a = a;
            c.b = b;
            pairs.push_back(c);
        }
    auto pool = ThreadPool::acquire(o.threads);
    std::vector<std::vector<Clash>> found(static_cast<size_t>(pool->size()));
    pool->parallel_for(pairs.size(), 1, [&](int w, size_t k) {
        EvalOut e;
        eval_pair(pairs[k], o, false, true, e);
        if (e.is_clash) found[static_cast<size_t>(w)].push_back(e.clash);
    });
    std::vector<Clash> all;
    for (auto& v : found) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end(), [](const Clash& x, const Clash& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    return all;
}

}  // namespace fc
