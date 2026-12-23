// sweep.cpp: continuous check of a planned motion (Scene::sweep).
//
// move() answers "is this placement fine?".  A cart pushed through a thin wall is fine
// before and fine after, so a path needs its own question: "how far can these objects
// travel before a pair that is fine now reaches its limit?".
//
// Motion model.  Each moving object goes from its current placement X0 to its target X1
// along the constant-twist (screw) motion of the world displacement D = X1 * X0^-1: a
// straight line when D is a translation, a turn about a fixed axis when D is a rotation
// about a pivot, a helix in general.  Two movers whose whole motions agree (their twists,
// not just their end placements) keep their relative placement: such a pair is judged
// once, at the start.  Explicit groups and Ignore rules are the only pairs left out.
//
// Proof technique: conservative advancement.  No point of an object moves faster than
//     L = sqrt((theta * rho)^2 + h^2)        per unit of the path parameter t,
// with theta the turn, h the travel along the screw axis and rho the largest distance of
// the object from that axis.  The distance f(t) between two objects is therefore
// Lipschitz with constant L_a + L_b: if f(t) = d then f > need on [t, t + (d - need) / L).
// Stepping by that amount with an exact (certified) distance at every stop either
// reaches the end of the path, which proves the pair clear all the way, or converges on
// the first parameter at which the pair comes within `tol` of its limit.  Every step
// lands tol/2 short of the limit, so the reported parameter is itself a clear pose.
// Such an event says the pair is within tol of its limit there; it does not say the
// pair would go on to violate it (a path may graze the limit and move away again).
//
// What distance cannot prove: a contact-allowed pair that already touches (a tool on its
// floor) has distance 0 all along.  Such a pair is proven by a separating plane when a
// bound on how far the motion carries either object across that plane stays within the
// tolerated depth (sliding or turning on the floor), and is otherwise checked at closely
// spaced samples, which is reported as not certified.
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "fabclash/meshquery.hpp"
#include "fabclash/parallel.hpp"
#include "fabclash/scene.hpp"

namespace fc {
namespace {

using Clock = std::chrono::steady_clock;

inline double box_dist2(const Box3d& a, const Box3d& b) {
    double d2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        const double g = std::max(a.lo[k] - b.hi[k], b.lo[k] - a.hi[k]);
        if (g > 0.0) d2 += g * g;
    }
    return d2;
}

// World box of a mesh under a placement (from its local bounds; rounded outward).
Box3d placed_box(const Mesh& M, const Xform& X) {
    Box3d b;
    double c[3], h[3], wc[3];
    for (int k = 0; k < 3; ++k) {
        c[k] = 0.5 * (M.lo[k] + M.hi[k]);
        h[k] = 0.5 * (M.hi[k] - M.lo[k]);
    }
    X.apply(c, wc);
    for (int i = 0; i < 3; ++i) {
        double r = std::fabs(X.R[i][0]) * h[0] + std::fabs(X.R[i][1]) * h[1] + std::fabs(X.R[i][2]) * h[2];
        r += 8.0 * DBL_EPSILON * (std::fabs(wc[i]) + r + M.max_abs + std::fabs(X.t[i])) + 1e-12;
        b.lo[i] = wc[i] - r;
        b.hi[i] = wc[i] + r;
    }
    return b;
}

struct Screw {
    bool rot = false;
    double u[3] = {0, 0, 1};  // axis direction
    double theta = 0;         // turn over the whole motion, in [0, pi]
    double c[3] = {0, 0, 0};  // the point of the axis closest to the origin
    double h = 0;             // travel along the axis over the whole motion
    double d[3] = {0, 0, 0};  // the translation when there is no turn
    double Rd[3][3];          // the world displacement D = to * from^-1
    double td[3];
};

Screw make_screw(const Xform& from, const Xform& to) {
    Screw s;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) s.Rd[i][j] = to.R[i][0] * from.R[j][0] + to.R[i][1] * from.R[j][1] + to.R[i][2] * from.R[j][2];
    for (int i = 0; i < 3; ++i) s.td[i] = to.t[i] - (s.Rd[i][0] * from.t[0] + s.Rd[i][1] * from.t[1] + s.Rd[i][2] * from.t[2]);
    for (int k = 0; k < 3; ++k) s.d[k] = to.t[k] - from.t[k];

    // Rotation matrix -> unit quaternion (w, x, y, z), the numerically stable branch each time.
    const double (*R)[3] = s.Rd;
    double w, x, y, z;
    const double tr = R[0][0] + R[1][1] + R[2][2];
    if (tr > 0.0) {
        const double q = std::sqrt(tr + 1.0) * 2.0;
        w = 0.25 * q;
        x = (R[2][1] - R[1][2]) / q;
        y = (R[0][2] - R[2][0]) / q;
        z = (R[1][0] - R[0][1]) / q;
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
        const double q = std::sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0;
        w = (R[2][1] - R[1][2]) / q;
        x = 0.25 * q;
        y = (R[0][1] + R[1][0]) / q;
        z = (R[0][2] + R[2][0]) / q;
    } else if (R[1][1] > R[2][2]) {
        const double q = std::sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0;
        w = (R[0][2] - R[2][0]) / q;
        x = (R[0][1] + R[1][0]) / q;
        y = 0.25 * q;
        z = (R[1][2] + R[2][1]) / q;
    } else {
        const double q = std::sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0;
        w = (R[1][0] - R[0][1]) / q;
        x = (R[0][2] + R[2][0]) / q;
        y = (R[1][2] + R[2][1]) / q;
        z = 0.25 * q;
    }
    if (w < 0.0) {
        w = -w;
        x = -x;
        y = -y;
        z = -z;
    }
    const double vn = std::sqrt(x * x + y * y + z * z);
    if (vn < 5e-15) return s;  // a turn below 1e-14 rad: a translation
    s.rot = true;
    s.theta = 2.0 * std::atan2(vn, w);
    s.u[0] = x / vn;
    s.u[1] = y / vn;
    s.u[2] = z / vn;
    s.h = s.td[0] * s.u[0] + s.td[1] * s.u[1] + s.td[2] * s.u[2];
    const double p[3] = {s.td[0] - s.h * s.u[0], s.td[1] - s.h * s.u[1], s.td[2] - s.h * s.u[2]};  // td across the axis
    const double cx[3] = {s.u[1] * p[2] - s.u[2] * p[1], s.u[2] * p[0] - s.u[0] * p[2], s.u[0] * p[1] - s.u[1] * p[0]};
    const double cot = w / vn;  // cot(theta / 2)
    for (int k = 0; k < 3; ++k) s.c[k] = 0.5 * (p[k] + cot * cx[k]);  // solves (I - Rd) c = p
    return s;
}

Xform screw_at(const Screw& s, const Xform& from, const Xform& to, double t) {
    if (!(t > 0.0)) return from;
    if (t >= 1.0) return to;
    Xform X = from;
    if (!s.rot) {
        for (int k = 0; k < 3; ++k) X.t[k] = from.t[k] + t * s.d[k];
        return X;
    }
    const double phi = t * s.theta, sn = std::sin(phi), sh = std::sin(0.5 * phi), hc = 2.0 * sh * sh;  // hc = 1 - cos(phi)
    const double* u = s.u;
    const double K[3][3] = {{0, -u[2], u[1]}, {u[2], 0, -u[0]}, {-u[1], u[0], 0}};
    double Rt[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Rt[i][j] = (i == j ? 1.0 : 0.0) + sn * K[i][j] + hc * (u[i] * u[j] - (i == j ? 1.0 : 0.0));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) X.R[i][j] = Rt[i][0] * from.R[0][j] + Rt[i][1] * from.R[1][j] + Rt[i][2] * from.R[2][j];
    const double* c = s.c;
    const double uc[3] = {u[1] * c[2] - u[2] * c[1], u[2] * c[0] - u[0] * c[2], u[0] * c[1] - u[1] * c[0]};
    for (int i = 0; i < 3; ++i)  // Rt * t0 + (I - Rt) c + t h u, with (I - Rt) c = hc * c - sn * (u x c) because c is across u
        X.t[i] = Rt[i][0] * from.t[0] + Rt[i][1] * from.t[1] + Rt[i][2] * from.t[2] + hc * c[i] - sn * uc[i] + t * s.h * u[i];
    return X;
}

// Upper bound on the speed (per unit of t) of any point of the mesh along the screw.
double screw_speed(const Screw& s, const Mesh& M, const Xform& from) {
    if (!s.rot) return std::sqrt(s.d[0] * s.d[0] + s.d[1] * s.d[1] + s.d[2] * s.d[2]) * (1.0 + 1e-12);
    double p[3];
    from.apply(M.sphere_c, p);
    const double v[3] = {p[0] - s.c[0], p[1] - s.c[1], p[2] - s.c[2]};
    const double a = v[0] * s.u[0] + v[1] * s.u[1] + v[2] * s.u[2];
    const double q[3] = {v[0] - a * s.u[0], v[1] - a * s.u[1], v[2] - a * s.u[2]};
    const double reach = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) + M.sphere_r;
    return std::sqrt(s.theta * reach * s.theta * reach + s.h * s.h) * (1.0 + 1e-9) + 1e-15;
}

// Upper bound, for each world axis, on how far any point of the mesh gets from where it
// started along that axis at any time of the motion.  A point at distance r from the screw
// axis is displaced across the axis by a chord of at most 2 r sin(theta / 2), a vector
// perpendicular to u; its component along e_k is at most |u x e_k| times its length.  The
// travel along the axis adds |h u_k|.  The last term covers the rounding of the poses.
void axis_travel(const Screw& s, const Mesh& M, const Xform& from, const Xform& to, double L, double out[3]) {
    double scale = 2.0 * M.sphere_r + L;
    for (int k = 0; k < 3; ++k) scale += std::fabs(from.t[k]) + std::fabs(to.t[k]);
    const double round = 64.0 * DBL_EPSILON * scale + 1e-12;
    if (!s.rot) {
        for (int k = 0; k < 3; ++k) out[k] = std::fabs(s.d[k]) * (1.0 + 1e-12) + round;
        return;
    }
    double p[3];
    from.apply(M.sphere_c, p);
    const double v[3] = {p[0] - s.c[0], p[1] - s.c[1], p[2] - s.c[2]};
    const double a = v[0] * s.u[0] + v[1] * s.u[1] + v[2] * s.u[2];
    const double q[3] = {v[0] - a * s.u[0], v[1] - a * s.u[1], v[2] - a * s.u[2]};
    const double reach = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) + M.sphere_r;
    const double chord = 2.0 * reach * std::sin(0.5 * std::min(s.theta, 3.14159265358979323846));
    for (int k = 0; k < 3; ++k) {
        const double ui = s.u[(k + 1) % 3], uj = s.u[(k + 2) % 3];
        out[k] = (std::fabs(s.h * s.u[k]) + chord * std::sqrt(ui * ui + uj * uj)) * (1.0 + 1e-9) + round;
    }
}

struct Mover {
    u32 id = 0;
    Xform to;
    Screw sc;
    double L = 0;
    double travel[3] = {0, 0, 0};  // bound on the displacement of any point along each world axis
    double w[3] = {0, 0, 0};       // the twist of the motion: a point p moves with velocity w x p + v
    double v[3] = {0, 0, 0};       //   (per unit of t, constant over the whole path)
    double ctr[3] = {0, 0, 0};     // centre of the swept box, and
    double rad = 0;                //   its half diagonal: every point of the object stays within rad of ctr
    Box3d hull;
    std::vector<Box3d> seg;
};

// How fast the placement of one mover relative to the other can change, per unit of t.
// Seen from a frame carried along by a's motion, a point p of b moves with velocity
//     (w_b - w_a) x p + (v_b - v_a)  =  dw x (p - c) + (dv + dw x c)        for any c,
// and b stays within rad of the centre c of its swept box, so no point of b moves faster
// than |dw| rad + |dv + dw x c| relative to a.  The same holds with the roles exchanged;
// the smaller of the two is used.  The distance between the two objects, and the depth of
// a contact between them, cannot change faster than that.
//
// The twists are compared, not the end placements: half a turn one way and half a turn
// the other way end alike and pass through each other on the way, and their twists differ
// by a full turn.  The last term covers the rounding of the poses along the path.
double relative_drift(const Mover& a, const Mover& b) {
    double dw[3], dv[3], dwn = 0.0, scale = a.rad + b.rad;
    for (int k = 0; k < 3; ++k) {
        dw[k] = b.w[k] - a.w[k];
        dv[k] = b.v[k] - a.v[k];
        dwn += dw[k] * dw[k];
        scale += std::fabs(a.v[k]) + std::fabs(b.v[k]) + std::fabs(a.ctr[k]) + std::fabs(b.ctr[k]);
    }
    dwn = std::sqrt(dwn);
    auto seen_from = [&](const Mover& m) {
        const double* c = m.ctr;
        const double e[3] = {dv[0] + dw[1] * c[2] - dw[2] * c[1], dv[1] + dw[2] * c[0] - dw[0] * c[2], dv[2] + dw[0] * c[1] - dw[1] * c[0]};
        return dwn * m.rad + std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    };
    return std::min(seen_from(a), seen_from(b)) * (1.0 + 1e-9) + 32.0 * DBL_EPSILON * scale;
}

// Two movers whose relative placement cannot change by more than this over the whole path
// are on one motion: the pair is judged at the start, with the drift taken off its margin.
constexpr double kCommonMotion = 1e-9;

struct Job {
    u32 a = 0, b = 0;
    i32 ma = -1, mb = -1;  // mover slots of a and b (-1: does not move)
    double drift = std::numeric_limits<double>::infinity();  // two movers: relative_drift() of the pair
    double required = 0;
    Policy policy = Policy::Check;
};

}  // namespace

Xform screw_pose(const Xform& from, const Xform& to, double t) { return screw_at(make_screw(from, to), from, to, t); }

SweepResult Scene::sweep(const u32* ids, const Xform* targets, size_t n, const Options& o, const SweepOptions& so) {
    const auto t0 = Clock::now();
    SweepResult res;
    o.validate();
    if (!std::isfinite(so.tol) || !std::isfinite(so.sample_step) || !(so.tol > 0.0) || !(so.sample_step > 0.0) || so.max_samples == 0 || so.max_steps == 0)
        throw std::invalid_argument("Scene::sweep: tol, sample_step, max_samples and max_steps must be positive");
    if (rules_dirty_ || boxes_touch_ != o.eps_touch) refresh_rules(o.eps_touch);
    const double touch = o.eps_touch;

    // 1. The movers: their screws, speed bounds and swept boxes.
    std::vector<Mover> mv(n);
    std::vector<i32> slot(inst_.size(), -1);
    for (size_t k = 0; k < n; ++k) {
        const u32 id = ids[k];
        if (id >= inst_.size() || !inst_[id].alive) throw std::invalid_argument("Scene::sweep: unknown or removed instance id");
        if (slot[id] >= 0) throw std::invalid_argument("Scene::sweep: duplicate instance id");
        if (!targets[k].usable()) throw std::invalid_argument("Scene::sweep: a placement is not finite or out of range");
        slot[id] = static_cast<i32>(k);
        const Instance& I = inst_[id];
        const Mesh& M = *meshes_[I.mesh];
        Mover& m = mv[k];
        m.id = id;
        m.to = internal_xf(I.mesh, targets[k]);
        m.sc = make_screw(I.xf, m.to);
        m.L = screw_speed(m.sc, M, I.xf);
        axis_travel(m.sc, M, I.xf, m.to, m.L, m.travel);
        const Box3d b0 = placed_box(M, I.xf), b1 = placed_box(M, m.to);
        if (!m.to.usable()) throw std::invalid_argument("Scene::sweep: a placement is not finite or out of range");
        if (!m.sc.rot) {  // a translated box sweeps a convex set: the two ends enclose it
            Box3d j;
            for (int a = 0; a < 3; ++a) {
                j.lo[a] = std::min(b0.lo[a], b1.lo[a]);
                j.hi[a] = std::max(b0.hi[a], b1.hi[a]);
            }
            m.seg.push_back(j);
        } else {  // pieces of the path, each enclosed by the box at its middle plus what the object can travel in half a piece
            const int ns = static_cast<int>(std::min(32.0, std::max(1.0, std::ceil(m.L / std::max(0.5 * M.sphere_r, 1e-9)))));
            for (int i = 0; i < ns; ++i) {
                Box3d b = placed_box(M, screw_at(m.sc, I.xf, m.to, (i + 0.5) / ns));
                const double pad = m.L * (0.5 / ns) * (1.0 + 1e-9) + 1e-12;
                for (int a = 0; a < 3; ++a) {
                    b.lo[a] -= pad;
                    b.hi[a] += pad;
                }
                m.seg.push_back(b);
            }
        }
        m.hull = m.seg[0];
        for (const Box3d& b : m.seg)
            for (int a = 0; a < 3; ++a) {
                m.hull.lo[a] = std::min(m.hull.lo[a], b.lo[a]);
                m.hull.hi[a] = std::max(m.hull.hi[a], b.hi[a]);
            }
        double r2 = 0.0;
        for (int a = 0; a < 3; ++a) {
            m.ctr[a] = 0.5 * (m.hull.lo[a] + m.hull.hi[a]);
            const double e = std::max(m.hull.hi[a] - m.ctr[a], m.ctr[a] - m.hull.lo[a]);
            r2 += e * e;
            m.w[a] = m.sc.rot ? m.sc.theta * m.sc.u[a] : 0.0;
        }
        m.rad = std::sqrt(r2) * (1.0 + 1e-12);
        if (m.sc.rot) {  // velocity w x (p - c) + h u
            const double* c = m.sc.c;
            const double wc[3] = {m.w[1] * c[2] - m.w[2] * c[1], m.w[2] * c[0] - m.w[0] * c[2], m.w[0] * c[1] - m.w[1] * c[0]};
            for (int a = 0; a < 3; ++a) m.v[a] = m.sc.h * m.sc.u[a] - wc[a];
        } else {
            for (int a = 0; a < 3; ++a) m.v[a] = m.sc.d[a];
        }
    }

    // 2. Broad phase: everything the swept boxes can reach.
    std::vector<Job> jobs;
    for (size_t k = 0; k < n; ++k) {
        const Mover& m = mv[k];
        const u32 id = m.id;
        const Instance& I = inst_[id];
        Box3d q = m.hull;
        for (int a = 0; a < 3; ++a) {
            q.lo[a] -= I.influence + touch + so.tol;
            q.hi[a] += I.influence + touch + so.tol;
        }
        tree_.query(q, [&](u32 j) {
            if (j == id || slot[j] >= 0) return;
            Job jb;
            if (!pair_rule(std::min(id, j), std::max(id, j), jb.required, jb.policy)) return;
            const double reach = violation_distance(jb.required, o) + so.tol;
            bool near = false;
            for (const Box3d& s : m.seg)
                if (box_dist2(s, inst_[j].box) <= reach * reach) {
                    near = true;
                    break;
                }
            if (!near) return;
            jb.a = std::min(id, j);
            jb.b = std::max(id, j);
            (id < j ? jb.ma : jb.mb) = static_cast<i32>(k);
            jobs.push_back(jb);
        });
    }
    // Movers meet each other as well: sort and sweep over their swept boxes.  Every pair the
    // rules do not leave out becomes a job, also two movers on one motion (a pair that is in
    // violation at the start has to be reported; see relative_drift for how it is settled).
    if (n > 1) {
        std::vector<Box3d> wide(n);  // each swept box grown by the object's share of the largest distance a pair can require
        Box3d all = mv[0].hull;
        for (size_t k = 0; k < n; ++k) {
            const double pad = inst_[mv[k].id].influence + touch + so.tol;
            for (int a = 0; a < 3; ++a) {
                wide[k].lo[a] = mv[k].hull.lo[a] - pad;
                wide[k].hi[a] = mv[k].hull.hi[a] + pad;
                all.lo[a] = std::min(all.lo[a], wide[k].lo[a]);
                all.hi[a] = std::max(all.hi[a], wide[k].hi[a]);
            }
        }
        int ax = 0;
        for (int a = 1; a < 3; ++a)
            if (all.hi[a] - all.lo[a] > all.hi[ax] - all.lo[ax]) ax = a;
        const int ay = (ax + 1) % 3, az = (ax + 2) % 3;
        std::vector<size_t> ord(n);
        std::iota(ord.begin(), ord.end(), size_t{0});
        std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return wide[x].lo[ax] != wide[y].lo[ax] ? wide[x].lo[ax] < wide[y].lo[ax] : x < y; });
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n && wide[ord[j]].lo[ax] <= wide[ord[i]].hi[ax]; ++j) {
                const size_t k = std::min(ord[i], ord[j]), l = std::max(ord[i], ord[j]);
                if (wide[k].lo[ay] > wide[l].hi[ay] || wide[l].lo[ay] > wide[k].hi[ay] || wide[k].lo[az] > wide[l].hi[az] ||
                    wide[l].lo[az] > wide[k].hi[az])
                    continue;
                Job jb;
                jb.drift = relative_drift(mv[k], mv[l]);
                if (jb.drift <= kCommonMotion) {  // on one motion, and too far apart at the start for any rule: nothing to do
                    const Instance& P = inst_[mv[k].id];
                    const Instance& Q = inst_[mv[l].id];
                    const double far = P.influence + Q.influence + 2.0 * touch + kCommonMotion;
                    if (box_dist2(P.box, Q.box) > far * far) continue;
                }
                const u32 a = std::min(mv[k].id, mv[l].id), b = std::max(mv[k].id, mv[l].id);
                if (!pair_rule(a, b, jb.required, jb.policy)) continue;
                const double reach = violation_distance(jb.required, o) + so.tol;
                if (box_dist2(mv[k].hull, mv[l].hull) > reach * reach) continue;
                jb.a = a;
                jb.b = b;
                jb.ma = static_cast<i32>(mv[k].id == a ? k : l);
                jb.mb = static_cast<i32>(mv[k].id == a ? l : k);
                jobs.push_back(jb);
            }
    }
    res.pairs = jobs.size();

    // 3. Each pair on its own.
    std::mutex mu;
    std::atomic<double> best{2.0};  // earliest event so far (first_only: later work is pointless)
    std::atomic<u64> n_steps{0}, n_box{0}, n_resting{0}, n_sampled{0}, n_rigid{0};
    auto pose = [&](i32 m, u32 id, double t) {
        return m < 0 ? inst_[id].xf : screw_at(mv[static_cast<size_t>(m)].sc, inst_[id].xf, mv[static_cast<size_t>(m)].to, t);
    };
    // No faster than this can the two objects of a pair approach each other: the sum of
    // their own speed bounds, or for two movers the speed of one relative to the other,
    // which is far smaller when both go the same way.
    auto speed = [&](const Job& J) {
        return std::min(J.drift, (J.ma >= 0 ? mv[static_cast<size_t>(J.ma)].L : 0.0) + (J.mb >= 0 ? mv[static_cast<size_t>(J.mb)].L : 0.0));
    };
    auto report = [&](const SweepHit& h) {
        {
            std::lock_guard<std::mutex> lock(mu);
            res.hits.push_back(h);
        }
        double cur = best.load();
        while (h.t < cur && !best.compare_exchange_weak(cur, h.t)) {
        }
    };
    auto fill_points = [](SweepHit& h, const PairAnswer& ans) {
        for (int k = 0; k < 3; ++k) {
            h.pa[k] = ans.pa[k];
            h.pb[k] = ans.pb[k];
        }
    };

    // Conservative advancement from parameter t.  Returns true only when called with
    // at_start and the pair turns out to sit at its limit already (nothing is reported).
    auto advance = [&](const Job& J, double t, u32 sta, u32 stb, bool at_start) -> bool {
        const Mesh& MA = *meshes_[inst_[J.a].mesh];
        const Mesh& MB = *meshes_[inst_[J.b].mesh];
        const double need = violation_distance(J.required, o);
        const double L = speed(J);
        if (!(L > 0.0)) return false;
        const double small = 0.25 * std::min(MA.sphere_r, MB.sphere_r);
        u32 steps = 0;
        bool first = at_start;
        for (;;) {
            if (so.first_only && t > best.load(std::memory_order_relaxed)) return false;  // clear up to the earliest event
            const double rem = 1.0 - t;
            const Xform XA = pose(J.ma, J.a, t), XB = pose(J.mb, J.b, t);
            const double gain = std::sqrt(box_dist2(placed_box(MA, XA), placed_box(MB, XB))) - need - 0.5 * so.tol;
            if (gain >= L * rem) return false;  // the boxes alone prove the rest of the path
            if (gain > 0.0 && (gain >= 0.1 * L * rem || gain >= small)) {
                t += gain / L * (1.0 - 1e-12);
                first = false;
                n_box.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const double cap = need + L * rem * (1.0 + 1e-9) + so.tol;  // farther than this: clear to the end
            const PairAnswer ans = pair_distance(MA, XA, MB, XB, cap, need, sta, stb, o.max_visits, true, o.eps_clear, need);
            n_steps.fetch_add(1, std::memory_order_relaxed);
            const bool found = ans.ta != kNoTri;
            SweepHit h;
            h.a = J.a;
            h.b = J.b;
            h.t = h.t_clear = t;
            h.required = J.required;
            if (ans.incomplete || ++steps > so.max_steps) {  // no proof beyond t: fail safe
                h.status = Status::Unknown;
                h.distance = found ? ans.dist : 0.0;
                if (found) fill_points(h, ans);
                report(h);
                return false;
            }
            const double d = std::max(0.0, ans.lower - relative_guard(MA, XA, MB, XB, o));
            if (d <= need + so.tol) {
                if (first) return true;
                h.status = J.required > 0.0 ? Status::Clearance : Status::Contact;
                h.distance = found ? ans.dist : d;
                h.violating = J.policy == Policy::Check && found && ans.dist <= need;  // normally false: the step stops short
                if (found) fill_points(h, ans);
                report(h);
                return false;
            }
            first = false;
            if (found) {
                sta = ans.ta;
                stb = ans.tb;
            }
            t += (d - need - 0.5 * so.tol) / L * (1.0 - 1e-12);
            if (t >= 1.0) return false;
        }
    };

    // Closely spaced samples, for what distance alone cannot follow: a contact-allowed
    // pair that rests in contact (resting), or a checked pair that starts at its limit.
    auto sample = [&](const Job& J, bool resting) {
        n_sampled.fetch_add(1, std::memory_order_relaxed);
        const Mesh& MA = *meshes_[inst_[J.a].mesh];
        const Mesh& MB = *meshes_[inst_[J.b].mesh];
        const double need = violation_distance(J.required, o);
        const double L = speed(J);
        if (!(L > 0.0)) return;
        const u32 ns = static_cast<u32>(std::min(static_cast<double>(so.max_samples), std::max(1.0, std::ceil(L / so.sample_step))));
        double tprev = 0.0;
        for (u32 i = 1; i <= ns; ++i) {
            if (so.first_only && tprev > best.load(std::memory_order_relaxed)) return;
            const double t = i == ns ? 1.0 : static_cast<double>(i) / ns;
            const Xform XA = pose(J.ma, J.a, t), XB = pose(J.mb, J.b, t);
            const PairAnswer ans =
                pair_distance(MA, XA, MB, XB, need + 2.0 * so.tol, touch, kNoTri, kNoTri, o.max_visits, true, o.eps_clear, need);
            n_steps.fetch_add(1, std::memory_order_relaxed);
            const bool found = ans.ta != kNoTri;
            SweepHit h;
            h.a = J.a;
            h.b = J.b;
            h.t = t;
            h.t_clear = tprev;
            h.required = J.required;
            h.certified = false;
            h.distance = found ? ans.dist : 0.0;
            if (found) fill_points(h, ans);
            if (ans.incomplete) {
                h.status = Status::Unknown;
                report(h);
                return;
            }
            if (found && ans.dist <= touch) {
                if (!resting) {
                    h.status = Status::Contact;
                    h.violating = true;
                    report(h);
                    return;
                }
                if (penetration_exceeds(MA, XA, MB, XB, touch, o.eps_depth)) {
                    h.status = Status::Hard;
                    h.violating = true;
                    report(h);
                    return;
                }
            } else if (!resting && found && ans.dist <= need) {
                h.status = Status::Clearance;
                h.violating = true;
                report(h);
                return;
            } else if (ans.lower > need + so.tol) {  // apart again: from here on distance can follow it
                advance(J, t, ans.ta, ans.ta == kNoTri ? kNoTri : ans.tb, false);
                return;
            }
            tprev = t;
        }
    };

    // Contact is allowed for the pair and a plane keeps the two apart for the whole motion:
    // at the start they are separated along a world axis up to some overlap, and that overlap
    // plus the farthest the motion can carry any point of either object along the axis stays
    // within the tolerated depth.  No point can then get deeper than eps_depth into the other
    // object, wherever the path takes them (a cart rolling from one floor slab onto the next,
    // a tool sliding or turning on its floor).  The travel is a bound over the whole motion,
    // not a test of the axis direction: a turn about an axis a microradian off the vertical
    // sinks a point 800 m out by 0.8 mm, and it is the bound that sees it.
    auto plane_between = [&](const Job& J) {
        const Instance& A = inst_[J.a];
        const Instance& B = inst_[J.b];
        for (int k = 0; k < 3; ++k) {
            const double room = o.eps_depth - (J.ma >= 0 ? mv[static_cast<size_t>(J.ma)].travel[k] : 0.0) -
                                (J.mb >= 0 ? mv[static_cast<size_t>(J.mb)].travel[k] : 0.0);
            if (A.box.lo[k] + room >= B.box.hi[k] || B.box.lo[k] + room >= A.box.hi[k]) return true;
        }
        return false;
    };

    auto process = [&](const Job& J) {
        const Instance& A = inst_[J.a];
        const Instance& B = inst_[J.b];
        const double need = violation_distance(J.required, o);
        if (J.policy == Policy::AllowContact && plane_between(J)) {
            n_resting.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Two movers on one motion: the relative placement stays what it is at the start, to
        // within `drift`, so one look at the start settles the whole path.
        const double drift = J.drift;
        const bool rigid = drift <= kCommonMotion;
        auto settled = [&] { n_rigid.fetch_add(1, std::memory_order_relaxed); };
        if (rigid && std::sqrt(box_dist2(A.box, B.box)) - drift > need) return settled();
        u32 sta = kNoTri, stb = kNoTri;
        if (box_dist2(A.box, B.box) <= need * need) {
            // The verdict at the start, by the same evaluation as every other check.
            Candidate c;
            c.a = J.a;
            c.b = J.b;
            c.required = J.required;
            c.policy = J.policy;
            EvalOut e;
            eval_pair(c, o, false, false, e);
            n_steps.fetch_add(1, std::memory_order_relaxed);
            if (e.is_clash) {  // already a violation: not followed along the path
                std::lock_guard<std::mutex> lock(mu);
                res.initial.push_back(e.clash);
                return;
            }
            const Mesh& MA = *meshes_[A.mesh];
            const Mesh& MB = *meshes_[B.mesh];
            if (e.touching) {  // contact allowed, they rest on each other, and no plane proves anything
                // carried along rigidly, the contact cannot get deeper than it is plus the drift
                if (rigid && o.eps_depth > drift && !penetration_exceeds(MA, A.xf, MB, B.xf, touch, o.eps_depth - drift)) return settled();
                sample(J, true);
                return;
            }
            sta = e.ta;
            stb = e.tb;
            if (rigid) {  // clear at the start: by more than the drift?
                const PairAnswer q = pair_distance(MA, A.xf, MB, B.xf, need + 2.0 * drift + 1e-12, need, sta, stb, o.max_visits, true, o.eps_clear, need);
                n_steps.fetch_add(1, std::memory_order_relaxed);
                if (!q.incomplete && q.lower - drift - relative_guard(MA, A.xf, MB, B.xf, o) > need) return settled();
            }
        }
        if (advance(J, 0.0, sta, stb, true)) sample(J, false);
    };

    if (jobs.size() >= o.parallel_min && o.threads != 1) {
        ThreadPool::acquire(o.threads)->parallel_for(jobs.size(), 1, [&](int, size_t i) { process(jobs[i]); });
    } else {
        for (const Job& J : jobs) process(J);
    }

    // 4. Put the events in order.
    std::sort(res.hits.begin(), res.hits.end(), [](const SweepHit& x, const SweepHit& y) {
        return x.t != y.t ? x.t < y.t : (x.a != y.a ? x.a < y.a : x.b < y.b);
    });
    if (so.first_only && !res.hits.empty()) {
        const double first = res.hits.front().t;
        res.hits.erase(std::remove_if(res.hits.begin(), res.hits.end(), [&](const SweepHit& h) { return h.t > first + 1e-12; }),
                       res.hits.end());
    }
    for (const SweepHit& h : res.hits) res.t_safe = std::min(res.t_safe, h.t_clear);
    std::sort(res.initial.begin(), res.initial.end(), [](const Clash& x, const Clash& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    res.steps = n_steps.load();
    res.box_steps = n_box.load();
    res.rigid = n_rigid.load();
    res.resting = n_resting.load();
    res.sampled = n_sampled.load();
    res.certified = res.sampled == 0;
    res.clear = res.certified && res.hits.empty() && res.initial.empty();
    res.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    return res;
}

}  // namespace fc
