// meshquery.hpp: solid-aware queries on a single mesh, used to turn "the surfaces
// touch" into a verdict (resting contact vs. real penetration vs. containment).
//
// Surface distance alone cannot tell a machine standing on the floor from a machine
// sunk 5 cm into it (both have distance 0), nor can it see an object that sits wholly
// inside another solid (distance > 0).  These helpers answer those questions for
// closed meshes.
#pragma once

#include "mesh.hpp"

namespace fc {

constexpr int kWindingUnknown = -1000000;

// Winding number of the surface around p (mesh-local coordinates), computed as the
// signed number of surface crossings of a ray from p.  For a closed surface it is 0
// outside and non-zero inside (+1 for an outward-oriented solid, -1 for an inverted
// one; overlapping closed components add up, which is why this is used instead of
// crossing parity).  A ray that passes too close to an edge or vertex is discarded;
// the value is returned once two independent rays agree, so one numerically unlucky
// ray cannot decide the answer.  kWindingUnknown if no two rays agree.
int mesh_winding(const Mesh& M, const double p[3]);

// Is some triangle of M within distance r of p?
bool mesh_any_within(const Mesh& M, const double p[3], double r);

// Squared distance from p to the surface of M (capped at upper2).
double mesh_point_dist2(const Mesh& M, const double p[3], double upper2);

// Is p inside the solid M and farther than `depth` from its surface?
bool mesh_deeper_than(const Mesh& M, const double p[3], double depth);

// Fill M.interior with up to max_points deep interior points (no-op for open meshes).
void compute_interior_points(Mesh& M, int max_points = 8);

struct PenetrationStats {
    u32 touching_pairs = 0;  // triangle pairs closer than eps_touch
    u32 probes = 0;          // points tested against a solid
};

// Given two meshes whose surfaces touch (distance <= eps_touch), decide whether they
// interpenetrate by more than eps_depth, i.e. whether some point of one surface lies
// inside the other solid, farther than eps_depth from its surface.
//
// Sound: `true` is only returned with such a point in hand (a certificate).
// Complete for penetrations deeper than eps_depth + (longest edge of the triangle that
// holds the deepest point); shallower ones are usually caught by the probes along the
// intersection curve, but that part is a heuristic.
bool penetration_exceeds(const Mesh& A, const Xform& XA, const Mesh& B, const Xform& XB, double eps_touch, double eps_depth,
                         PenetrationStats* st = nullptr);

// Is some connected component of `inner` inside the solid `outer`?  Only meaningful
// when the two surfaces do not touch (a component is then entirely in or out).
// Returns 1 = yes, 0 = no, -1 = could not be decided.
int contains_component(const Mesh& outer, const Xform& Xo, const Mesh& inner, const Xform& Xi);

}  // namespace fc
