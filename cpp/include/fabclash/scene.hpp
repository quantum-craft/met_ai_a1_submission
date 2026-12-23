// scene.hpp: the engine facade.
//
// A Scene holds assets (meshes with their BVHs), rigid instances of them, and the
// clearance rules; it maintains the set of current violations.  That set can be
// (re)computed from scratch (check_all: the plant-wide static check) or kept up to
// date incrementally (move: the real-time editing path).  Both paths run the same
// pair evaluation, and the tests assert that they always agree.
//
// Not thread-safe: one thread drives a Scene (it parallelises internally).
#pragma once

#include <bitset>
#include <cfloat>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "filter.hpp"
#include "mesh.hpp"
#include "tlas.hpp"

namespace fc {

// What a pair of object classes (or one specific pair of objects) is checked for.
enum class Policy : u8 {
    Check = 0,         // must stay `clearance` apart; touching is a violation
    Ignore = 1,        // never checked (e.g. structure against structure)
    AllowContact = 2,  // may touch (rest on / be fixed to) but must not penetrate
};

enum class Status : u8 {
    Clear = 0,      // not a violation (never stored)
    Clearance = 1,  // soft clash: surfaces apart, but closer than the required clearance
    Contact = 2,    // surfaces touch, penetration within eps_depth (and contact is not allowed for the pair)
    Hard = 3,       // the solids interpenetrate by more than eps_depth
    Contained = 4,  // one object (or a part of it) lies inside the other solid without touching its surface
    Unknown = 5,    // no verdict (work budget exhausted, or an inside test was undecidable): treat as a violation
};

struct Clash {
    u32 a = 0, b = 0;  // instance ids, a < b
    Status status = Status::Clear;
    bool exact = false;        // completed in-range traversal without early exit. No guarantee of metric accuracy.
    double distance = 0;       // policy query value (m). Certification can reduce it below the witness distance.
    double required = 0;       // clearance required for this pair
    double pa[3] = {0, 0, 0};  // surface witnesses, world frame, valid only with triangle ids
    double pb[3] = {0, 0, 0};
    u32 ta = kNoTri, tb = kNoTri;  // witness triangles (original indices in each asset)
};

struct Options {
    void validate() const;
    double eps_touch = 1e-6;     // surfaces closer than this (1 um) are "touching"
    double eps_clear = 1e-9;     // a clearance is violated only at or below (required - eps_clear): objects placed
                                 // exactly at the limit pass, whatever the last bit of rounding says
    double eps_depth = 5e-4;     // penetration tolerated where contact is allowed (0.5 mm)
    double cache_margin = 0.05;  // extra search radius spent to earn skip-bounds while dragging
    int threads = 0;             // 0 = all hardware threads
    bool any_hit = false;        // stop at the first violating triangle pair, without measuring the minimum
    bool use_cache = true;       // temporal coherence on the move() path
    bool classify = true;        // tell Hard from Contact also for pairs where contact is not allowed anyway
    u32 max_visits = 0;          // per-pair traversal budget, 0 = unlimited; exceeding it yields Status::Unknown
    u32 parallel_min = 24;       // move(): use the thread pool only for at least this many pair evaluations
    bool use_projection = true;  // one extra slab per static tree node
    bool reuse_clearance = true; // exact translation keys within one CPU scan
    bool use_obb = true;         // broad phase: oriented-box separating-axis bound for rotated / diagonal objects
};

// One event on a swept path (Scene::sweep).
struct SweepHit {
    u32 a = 0, b = 0;      // instance ids, a < b
    double t = 0;          // path parameter in [0, 1] at which the pair reaches its limit
    double t_clear = 0;    // the pair is proven clear of its limit on [0, t_clear]  (t_clear <= t)
    double distance = 0;   // surface distance at t (certified lower bound)
    double required = 0;   // clearance required for the pair
    Status status = Status::Clearance;  // Clearance, Contact, Hard (sampled pairs) or Unknown (budget)
    bool certified = true;  // false: found by sampling (a contact-allowed pair that was already touching and has no
                            // separating plane, or a checked pair that starts at its limit)
    bool violating = false;  // true: the pose at t is itself a violation (a sampled pair caught inside its limit).
                             // false: the pair has come within tol of its limit, or a contact-allowed pair has come
                             // into contact, or the budget ran out; nothing is claimed about the path beyond t
    double pa[3] = {0, 0, 0};  // closest points at t, world frame
    double pb[3] = {0, 0, 0};
};

struct SweepOptions {
    bool first_only = true;     // stop at the earliest event (what "how far can I drag this?" needs)
    double tol = 1e-5;          // an event is reported once the distance is within tol of the limit
    double sample_step = 0.01;  // spacing of the samples for pairs that cannot be certified (metres of travel)
    u32 max_samples = 512;      // cap on those samples per pair
    u32 max_steps = 4096;       // cap on advancement steps per pair; beyond it the pair reports Unknown
};

struct SweepResult {
    // Every certified pair is proven free of new violations for path parameters in
    // [0, t_safe].  1 means the whole path.
    double t_safe = 1.0;
    bool certified = true;         // no pair had to be sampled (see SweepHit::certified)
    bool clear = true;             // certified, no event, and no pair of a moved object in violation at the start.
                                   // It speaks for this path and the pairs of the moved objects only: not for the
                                   // rest of the plant, and not for a scene that has changed since (see fabclash.Editor)
    std::vector<SweepHit> hits;    // events along the path, earliest first: a pair reaching its limit (see SweepHit)
    std::vector<Clash> initial;    // pairs already in violation at the start (not followed along the path)
    u64 pairs = 0;                 // pairs examined
    u64 steps = 0;                 // exact distance queries
    u64 box_steps = 0;             // advancement steps taken on box distances alone
    u64 resting = 0;               // contact-allowed pairs proven by a separating plane the motion cannot cross
    u64 rigid = 0;                 // pairs of movers on one motion (same twist), settled by their placement at the start
    u64 sampled = 0;               // pairs that had to be sampled: resting contact without such a plane, or a start at the limit
    double seconds = 0;
};

// The pose at parameter t of the constant-twist (screw) motion from `from` to `to`:
// a straight line for a pure translation, a turn about a fixed axis for a pivot, a
// helix in general.  t = 0 gives `from`, t = 1 gives `to`.
Xform screw_pose(const Xform& from, const Xform& to, double t);

struct Stats {
    u64 reused = 0;
    bool projected = false;
    u64 candidates = 0;  // pairs that survived the broad phase
    u64 evaluated = 0;   // pairs sent to the narrow phase
    u64 skipped = 0;     // pairs proven clear by the motion-bound cache without any geometry work
    u64 visits = 0;      // BVH node-pair visits
    u64 tri_tests = 0;   // triangle-triangle distance evaluations
    u64 clashes = 0;     // violations found by this call
    u64 touching = 0;    // pairs whose surfaces touch (they need the penetration test)
    u64 inside_tests = 0;  // pairs that needed the containment test
    double t_broad = 0, t_narrow = 0, t_total = 0;  // wall-clock seconds
    double t_distance = 0, t_penetration = 0, t_inside = 0;  // CPU seconds summed over threads
};

// One candidate pair produced by the broad phase.
struct Candidate {
    u32 a = 0, b = 0;     // a < b
    double required = 0;  // clearance required
    Policy policy = Policy::Check;
    u32 seed_ta = kNoTri, seed_tb = kNoTri;  // warm start (dynamic path)
    u32 owner = 0, slot = 0;                 // where to store the refreshed cache entry
};

// Distance at or below which a pair is a violation.
inline double violation_distance(double required, const Options& o) {
    const double d = required - o.eps_clear;
    return d > o.eps_touch ? d : o.eps_touch;
}

// Large local coordinates can cancel against a placement. A small final
// world position is not evidence that the relative arithmetic was accurate.
inline double relative_guard(const Mesh& a, const Xform& xa, const Mesh& b, const Xform& xb, const Options& o) {
    double scale = a.max_abs + b.max_abs;
    for (int k = 0; k < 3; ++k) scale += std::fabs(xa.t[k] - xb.t[k]);
    const double error = 64.0 * DBL_EPSILON * scale;
    return error > o.eps_clear ? error : 0.0;
}

class Scene {
   public:
    static constexpr int kMaxClasses = 64;

    Scene();
    Scene fork(bool protect_margins = false) const {
        Scene next = *this;
        next.protect_margins_ = protect_margins_ || protect_margins;
        return next;
    }
    u32 group_of(u32 id) const { return inst_.at(id).group; }

    // An asset whose geometry runs along a diagonal of its own frame (Mesh::obb_tight) is
    // stored re-expressed in its principal frame, and the rotation is folded into every
    // placement of it.  Boxes of an axis-aligned tree fit such geometry badly; in the
    // principal frame they fit as well as for any other asset.  Callers see none of this:
    // transforms, triangle indices and mesh() are the ones they supplied.  The
    // re-expressed vertices differ from the supplied ones by rounding only (1e-16 relative).
    u32 add_mesh(std::shared_ptr<Mesh> mesh, bool principal_frame = true);
    // group: instances sharing a non-zero group are parts of one assembly and are never
    //        checked against each other.
    // zone:  the space (storey / room) the object belongs to; 0 = spans several zones.
    //        Only rules declared same_zone_only look at it.
    // Registers the object only: it is examined by the next check_all().  While a plant
    // is being edited use insert(), which also checks it against its surroundings.
    // tolerance: how far the real surface may lie outside the model (tessellation chord
    //        error, as-built survey error).  The tolerances of both objects are added to
    //        the distance a checked pair must keep.
    u32 add_instance(u32 mesh, const Xform& xf, u16 cls = 0, double clearance = 0.0, u32 group = 0, u32 zone = 0,
                     double tolerance = 0.0);
    // Editing: add an object and bring the violation set up to date (O(log N) plus its neighbourhood).
    u32 insert(u32 mesh, const Xform& xf, u16 cls, double clearance, u32 group, u32 zone, const Options& o, Stats* st = nullptr,
               double tolerance = 0.0);
    // Editing: remove an object; the violations it took part in go away with it.  Ids are never reused.
    void remove_instance(u32 id);
    bool alive(u32 id) const { return id < inst_.size() && inst_[id].alive; }
    // Rule between two classes.  With same_zone_only the clearance is an *access*
    // distance: it is waived between objects of different zones (a wall or a slab is in
    // between), which are then only checked for collision.  The default is a *field*
    // distance (vibration, EMI): straight-line through anything, including floors.
    void set_rule(u16 class_a, u16 class_b, double clearance, Policy policy, bool same_zone_only = false);
    // Overrides the policy of the class rule for one pair of objects.  The clearance stays
    // the one written in the class rule (and the objects' own), so a pair switched to Check
    // must keep that distance even where the class rule itself is Ignore or AllowContact.
    void set_pair_policy(u32 a, u32 b, Policy policy);
    // Explicit exceptions are distinct from inherited class defaults (including AllowContact).
    std::optional<Policy> pair_policy(u32 a, u32 b) const;
    void clear_pair_policy(u32 a, u32 b);
    std::tuple<double, Policy, bool> class_rule(u16 ca, u16 cb) const;
    // Note: changing rules does not re-evaluate anything; call check_all() afterwards.

    size_t num_meshes() const { return meshes_.size(); }
    size_t num_instances() const { return inst_.size(); }
    u64 num_world_triangles() const;
    const Mesh& mesh(u32 i) const { return *user_meshes_[i]; }
    std::shared_ptr<Mesh> mesh_ptr(u32 i) const { return user_meshes_[i]; }
    bool in_principal_frame(u32 i) const { return reframed_[i] != 0; }
    u32 mesh_of(u32 id) const { return inst_[id].mesh; }
    u16 class_of(u32 id) const { return inst_[id].cls; }
    const Xform& transform(u32 id) const { return inst_[id].user_xf; }
    const Box3d& world_box(u32 id) const { return inst_[id].box; }
    double tolerance(u32 id) const { return inst_[id].tol; }
    // Distance the pair must keep and its policy; false if the pair is not checked at all.
    bool rule_for(u32 a, u32 b, double& required, Policy& policy) const {
        return a != b && pair_rule(a < b ? a : b, a < b ? b : a, required, policy);
    }

    // Plant-wide check from scratch (scenario 3).  Replaces the violation set.
    Stats check_all(const Options& o);
    // Only query instances of classes in 'from', keeping neighbours in 'to'.
    // Return a separate result, leaving the global violation set intact.
    struct Roles {
        std::bitset<kMaxClasses> from, to;
    };
    Stats check_roles(const Options& o, const Roles& roles, std::vector<Clash>& results);
    // Apply new placements to n objects and update the violation set incrementally
    // (scenario 1).  rigid_group = true declares that the n objects moved together as
    // one rigid body, so results among them are kept; the declaration is verified, and
    // the call silently falls back to the general path if it does not hold.
    Stats move(const u32* ids, const Xform* xfs, size_t n, const Options& o, bool rigid_group = false);

    // Continuous check of a planned motion (read-only: nothing is moved).  The n objects
    // travel from where they are to `targets` along screw_pose(); the result says how far
    // along that path they can go before a pair that is fine now reaches its limit, and
    // which pair that is.  "Clear at both ends" does not imply "clear in between" (a cart
    // pushed through a thin wall); this is the query that closes that gap.  Moved objects are
    // checked against each other too; two that follow one motion keep their relative placement
    // and are judged once, at the start (a violation between them is reported in `initial`).
    // Only group and Ignore exclusions leave a pair out.
    SweepResult sweep(const u32* ids, const Xform* targets, size_t n, const Options& o, const SweepOptions& so = SweepOptions());

    std::vector<Clash> clashes() const;  // current violations, sorted by (a, b)
    size_t num_clashes() const { return clashes_.size(); }

    // Reference implementation for verification: every pair of objects, no top-level
    // tree, O(n*m) triangle loops instead of BVH traversal.  Small scenes only.
    std::vector<Clash> check_all_reference(const Options& o) const;

    // Broad phase only: every pair of objects that could violate its rule.
    std::vector<Candidate> candidates(const Options& o, const Roles* roles = nullptr);
    // Narrow phase for one candidate; returns true if it is a violation.
    bool evaluate(const Candidate& c, const Options& o, Clash& out) const;
    // Replace the violation set.
    void install(std::vector<Clash>&& found);

    // The plant-wide check with the candidate pairs first screened by a batch filter
    // (filter.hpp): the CUDA backend, or the float32 host reference.  `filter` gets the
    // pair list and fills one flag per pair; pairs it clears skip the distance query,
    // everything else goes through the exact path, so the result is the same as
    // check_all()'s (the tests assert that).
    using PairFilter = std::function<void(const std::vector<FilterPair>&, std::vector<u8>&)>;
    Stats check_all_filtered(const Options& o, const PairFilter& filter, FilterStats* fs = nullptr);
    // The filter's question for each candidate: required distance plus the float32 band.
    std::vector<FilterPair> filter_pairs(const std::vector<Candidate>& cands, const Options& o) const;
    // The assets as the engine holds them (principal-frame copies where add_mesh made one).
    const std::vector<std::shared_ptr<Mesh>>& meshes() const { return meshes_; }

    int tree_height() const { return tree_.height(); }
    double tree_cost() const { return tree_.cost(); }
    bool tree_valid() const { return tree_.validate(); }

   private:
    struct CacheItem {
        u32 partner;
        u32 ta, tb;         // last witness triangles (BVH order, for the pair ordered a < b)
        double lb;          // certified lower bound on the distance when it was computed (0 = none)
        double odo_self;    // odometer readings at that time
        double odo_partner;
    };
    struct Instance {
        u32 mesh = 0;
        u32 group = 0;
        u32 zone = 0;
        u16 cls = 0;
        double clearance = 0;
        double tol = 0;        // geometric tolerance of this object
        Xform xf;              // placement of the asset as the engine holds it
        Xform user_xf;         // placement as the caller gave it (differs for principal-frame assets)
        Box3d box;             // world box enclosing the object
        Box3d fat;             // box inflated by the instance's influence radius
        double influence = 0;  // this object's share of the largest distance a pair with it can require
        // Oriented box in world coordinates (Mesh::obb_* carried by xf).
        double oc[3] = {0, 0, 0};
        double oax[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        double oh[3] = {0, 0, 0};
        bool obb_test = false;  // the oriented box can beat the world box (diagonal asset or rotated placement)
        i32 proxy = -1;
        bool alive = true;
        bool paired = false;  // named in at least one per-pair policy (saves the lookup for all others)
        u32 version = 0;
        double odo = 0;    // total distance any of its points may have travelled (monotone)
        double drift = 0;  // accumulated deviation from rigidity over rigid-group moves
        std::vector<CacheItem> cache;
        std::vector<u32> partners;  // instances it currently has a recorded violation with
    };
    struct EvalOut {
        Clash clash;
        bool is_clash = false;
        double lower = 0;
        u32 ta = kNoTri, tb = kNoTri;
        u32 visits = 0, tri_tests = 0;
        bool touching = false, inside_test = false;
        float t_distance = 0, t_penetration = 0, t_inside = 0;
    };

    bool pair_rule(u32 a, u32 b, double& required, Policy& policy) const;
    double influence_of(const Instance& I) const;
    void refresh_boxes(Instance& I, double touch) const;
    void refresh_rules(double touch);
    bool prepare_projection(double touch);
    // True if the oriented boxes prove the two objects farther apart than `need`.
    static bool obb_apart(const Instance& A, const Instance& B, double need);
    // known_apart: a filter has proven that the surfaces are farther apart than required,
    // so only containment is left to check.
    void eval_pair(const Candidate& c, const Options& o, bool dynamic, bool brute, EvalOut& out, bool known_apart = false) const;
    void record(const Clash& c);
    Stats scan(const Options& o, const Roles* roles, std::vector<Clash>* results);

    // Caller's placement -> placement of the engine's copy of the asset.
    Xform internal_xf(u32 mesh, const Xform& xf) const;

    std::vector<std::shared_ptr<Mesh>> meshes_;       // what the engine works on
    std::vector<std::shared_ptr<Mesh>> user_meshes_;  // what the caller supplied
    std::vector<u8> reframed_;
    std::vector<Instance> inst_;
    std::vector<double> rule_clear_;
    std::vector<u8> rule_policy_;
    std::vector<u8> rule_zone_;
    std::unordered_map<u64, Policy> pair_policy_;
    std::unordered_map<u64, Clash> clashes_;
    DynamicTree tree_;
    std::vector<u32> moved_stamp_, moved_slot_;
    u32 stamp_ = 0;
    bool protect_margins_ = false;
    bool rules_dirty_ = false;
    double boxes_touch_ = -1.0;  // eps_touch the fat boxes were built with
};

}  // namespace fc
