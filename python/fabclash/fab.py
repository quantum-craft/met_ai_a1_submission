"""Synthetic multi-storey wafer fab: the test bed and benchmark scene.

The plant is generated procedurally from an instanced asset library, like a real
digital twin (a few hundred distinct meshes, tens of thousands of placements):

    storeys repeat in tiers of three     sub-fab  ->  cleanroom  ->  plenum / utility
    every storey                         slab panels, columns, beams, exterior walls,
                                         a service spine with stairs, lift shafts, risers
    sub-fab                              pumps, chillers, tanks, pipe racks with pipe runs,
                                         branch pipes coming through wall sleeves
    cleanroom (waffle slab)              process tools, precision instruments with their
                                         own safety distance, hook-up pipes dropping through
                                         the waffle holes, OHT track, human work areas
    plenum                               air handlers, transformers, ducts, storage racks

It is *clean by construction* under the rule table below: check_all() must report no
violation at all.  That is itself a test of the checker (thousands of legitimate
contacts: things resting on floors, pipes on racks, volumes abutting, pipes passing
through openings with a gap).  inject_violations() then breaks the design in known
ways, and the checker has to report exactly those.

Units are metres.  x runs along the building, y across it, z up.
"""
from __future__ import annotations

import copy

import numpy as np

from . import shapes
from ._fabclash import Mesh, Policy, Scene, pair_distance

# ----------------------------------------------------------------------------- classes and rules
STRUCT, TOOL, PRECISION, UTILITY, POWER, PIPE, SUPPORT, AMHS, ACCESS, MOVER, MISC = range(11)
CLASS_NAMES = ["structure", "tool", "precision", "utility", "power", "pipe", "support", "amhs", "access", "mover", "misc"]

G = 8.0  # structural grid
H = 6.0  # storey height, slab top to slab top
SLAB_T = 0.75
CLEAR_H = H - SLAB_T
COL = 0.8
BEAM_W, BEAM_D = 0.5, 0.6
WALL_T = 0.25
SUBFAB, CLEANROOM, PLENUM = 0, 1, 2
KIND_NAMES = ["sub-fab", "cleanroom", "plenum"]

# Field distances: straight-line, through slabs and walls.
D_VIBRATION = 6.0  # precision instrument <-> rotating equipment
D_EMI = 8.0  # precision instrument <-> transformers / switchgear
D_LIFT = 12.0  # precision instrument <-> lift car (moving steel mass)


def default_rules():
    """(class_a, class_b, clearance, policy, same_zone_only) for every pair of classes.

    same_zone_only marks *access* distances (service space around equipment), which do
    not apply across a floor slab; the others are *field* distances and do."""
    C, I, A = Policy.CHECK, Policy.IGNORE, Policy.ALLOW_CONTACT
    R = {}

    def rule(a, b, clearance, policy, zone=False):
        R[(min(a, b), max(a, b))] = (float(clearance), policy, bool(zone))

    n = len(CLASS_NAMES)
    for a in range(n):
        for b in range(a, n):
            rule(a, b, 0.05, C)
    rule(STRUCT, STRUCT, 0, I)  # building elements are modelled touching / embedded in each other
    for c in (TOOL, PRECISION, UTILITY, POWER, SUPPORT, AMHS, ACCESS, MISC):
        rule(STRUCT, c, 0, A)  # they stand on, hang from or are fixed to the structure
    rule(STRUCT, PIPE, 0.025, C)  # pipes pass through openings and sleeves with an annular gap
    rule(STRUCT, MOVER, 0.05, C)  # running clearance of the lift car
    rule(TOOL, TOOL, 0.6, C, True)
    rule(TOOL, PRECISION, 0.6, C, True)
    rule(TOOL, UTILITY, 0.3, C, True)
    rule(TOOL, POWER, 0.9, C, True)
    rule(TOOL, PIPE, 0, A)  # hook-ups connect to the tool
    rule(TOOL, SUPPORT, 0.1, C)
    rule(TOOL, AMHS, 0.3, C)
    rule(TOOL, ACCESS, 0, A)
    rule(TOOL, MOVER, 0.3, C)
    rule(TOOL, MISC, 0.1, C)
    rule(PRECISION, PRECISION, 1.5, C)
    rule(PRECISION, UTILITY, D_VIBRATION, C)
    rule(PRECISION, POWER, D_EMI, C)
    rule(PRECISION, PIPE, 0, A)
    rule(PRECISION, SUPPORT, 0.3, C)
    rule(PRECISION, AMHS, 0.3, C)
    rule(PRECISION, ACCESS, 0, A)
    rule(PRECISION, MOVER, D_LIFT, C)
    rule(PRECISION, MISC, 0.5, C)
    rule(UTILITY, UTILITY, 0.3, C, True)
    rule(UTILITY, POWER, 0.9, C, True)
    rule(UTILITY, PIPE, 0, A)
    rule(UTILITY, SUPPORT, 0.05, C)
    rule(UTILITY, AMHS, 0.3, C)
    rule(UTILITY, ACCESS, 0, A)
    rule(UTILITY, MOVER, 0.3, C)
    rule(UTILITY, MISC, 0.1, C)
    rule(POWER, POWER, 0.9, C, True)
    rule(POWER, PIPE, 0.5, C)  # no piping next to electrical gear
    rule(POWER, SUPPORT, 0.1, C)
    rule(POWER, AMHS, 0.3, C)
    rule(POWER, ACCESS, 0, A)
    rule(POWER, MOVER, 0.3, C)
    rule(POWER, MISC, 0.9, C, True)
    rule(PIPE, PIPE, 0.05, C)  # parts of one run share a group and are exempt
    rule(PIPE, SUPPORT, 0, A)  # pipes lie on racks, ducts hang from hangers
    rule(PIPE, AMHS, 0.1, C)
    rule(PIPE, ACCESS, 0, A)
    rule(PIPE, MOVER, 0.1, C)
    rule(PIPE, MISC, 0.05, C)
    rule(SUPPORT, SUPPORT, 0, A)
    rule(SUPPORT, AMHS, 0, A)
    rule(SUPPORT, ACCESS, 0, A)
    rule(SUPPORT, MOVER, 0.1, C)
    rule(SUPPORT, MISC, 0, A)  # goods on shelves
    rule(AMHS, AMHS, 0, A)
    rule(AMHS, ACCESS, 0, A)
    rule(AMHS, MOVER, 0.3, C)
    rule(AMHS, MISC, 0.1, C)
    rule(ACCESS, ACCESS, 0, I)  # work areas may overlap each other
    rule(ACCESS, MOVER, 0, A)
    rule(ACCESS, MISC, 0, A)  # nothing may stand *in* a work area or an escape route
    rule(MOVER, MOVER, 0.5, C)
    rule(MOVER, MISC, 0.1, C)
    rule(MISC, MISC, 0, A)
    return [(a, b, c, p, z) for (a, b), (c, p, z) in sorted(R.items())]


# ----------------------------------------------------------------------------- model
class FabModel:
    """Plain-data description of a plant: assets, placements, rules.  build() turns it
    into a Scene; keeping the description separate lets the tests rebuild the same
    plant from scratch at any time."""

    def __init__(self, keep_geometry=False):
        self.geometry = {} if keep_geometry else None  # asset name -> (vertices, triangles), for drawing
        self._unwelded = {}  # preserve part topology where coincident vertices get welded
        self.mesh_names = []
        self.meshes = []
        self.mesh_lo = []
        self.mesh_hi = []
        self._mesh_index = {}
        self.mesh = []
        self.xf = []
        self.cls = []
        self.clearance = []
        self.tolerance = []
        self.group = []
        self.zone = []
        self.floor = []
        self.tag = []
        self.rules = default_rules()
        # Pairs of placements that are meant to touch although one of them may carry a
        # clearance of its own: a tool and its hook-up lines, its work area, its slab.
        self.contacts = []
        self.lots = []
        self.meta = {}
        self._next_group = 1

    # -- assets
    def add_mesh(self, name, vt, max_leaf=4):
        if name in self._mesh_index:
            raise ValueError(f"duplicate asset {name}")
        V, T = vt
        V = np.ascontiguousarray(V, dtype=np.float64)
        T = np.ascontiguousarray(T, dtype=np.uint32)
        self._mesh_index[name] = len(self.meshes)
        if self.geometry is not None:
            self.geometry[name] = (V, T)
        self.mesh_names.append(name)
        self.meshes.append(Mesh(V, T, max_leaf))
        if self.meshes[-1].num_verts < len(V):
            raw = V.copy(), T.copy()
            for arr in raw:
                arr.flags.writeable = False
            self._unwelded[len(self.meshes) - 1] = raw
        self.mesh_lo.append(V.min(0))
        self.mesh_hi.append(V.max(0))
        return len(self.meshes) - 1

    def has(self, name):
        return name in self._mesh_index

    def dims(self, name):
        i = self._mesh_index[name]
        return self.mesh_lo[i], self.mesh_hi[i]

    # -- placements
    def new_group(self):
        self._next_group += 1
        return self._next_group - 1

    def place(self, name, xf, cls, *, clearance=0.0, group=0, zone=0, floor=-1, tag=None, tolerance=0.0):
        self.mesh.append(self._mesh_index[name])
        self.tolerance.append(float(tolerance))
        self.xf.append(np.array(xf, dtype=np.float64))
        self.cls.append(int(cls))
        self.clearance.append(float(clearance))
        self.group.append(int(group))
        self.zone.append(int(zone))
        self.floor.append(int(floor))
        self.tag.append(tag or name)
        return len(self.mesh) - 1

    def __len__(self):
        return len(self.mesh)

    def world_box(self, i):
        lo, hi = self.mesh_lo[self.mesh[i]], self.mesh_hi[self.mesh[i]]
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        X = self.xf[i]
        wc = X[:3, :3] @ c + X[:3, 3]
        r = np.abs(X[:3, :3]) @ h
        return wc - r, wc + r

    def copy(self):
        m = copy.copy(self)  # assets are shared, placements are not
        for k in ("mesh", "xf", "cls", "clearance", "group", "zone", "floor", "tag", "lots", "tolerance", "contacts"):
            setattr(m, k, list(getattr(self, k)))
        m.xf = [x.copy() for x in self.xf]
        m.meta = dict(self.meta)
        return m

    def build(self, world=None):
        """Create the Scene.  ``world`` (4x4 rigid) places the whole plant somewhere else,
        e.g. rotated and far from the origin, to test that nothing depends on axis
        alignment or on small coordinates."""
        s = Scene()
        for mesh in self.meshes:
            s.add_mesh(mesh)
        for r in self.rules:
            s.set_rule(*r)
        X = np.array(self.xf)
        if world is not None:
            X = np.asarray(world, dtype=np.float64)[None] @ X
        s.add_instances(
            np.array(self.mesh, dtype=np.uint32),
            X,
            np.array(self.cls, dtype=np.uint32),
            np.array(self.clearance, dtype=np.float64),
            np.array(self.group, dtype=np.uint32),
            np.array(self.zone, dtype=np.uint32),
            np.array(self.tolerance, dtype=np.float64) if any(self.tolerance) else None,
        )
        for a, b in self.intended_contacts():
            s.set_pair_policy(a, b, Policy.ALLOW_CONTACT)
        return s

    def intended_contacts(self):
        """The pairs of ``contacts`` that have to be declared to the Scene one by one.

        The class rules already allow these pairs to touch, and a plain Scene asks nothing
        more of them.  A Scene that protects margins (the one inside ``fabclash.Editor``)
        keeps an object's own clearance and tolerance even where its class may be touched,
        so that an unrelated pipe cannot come up to an instrument; there the instrument's
        own lines, work area and slab must be named.  Pairs without a clearance or
        tolerance of their own need no declaration, and a pair whose class rule is not
        ALLOW_CONTACT is never relaxed here."""
        allowed = {(a, b) for a, b, _, policy, _ in self.rules if policy == Policy.ALLOW_CONTACT}
        out = []
        for a, b in self.contacts:
            if not (self.clearance[a] or self.clearance[b] or self.tolerance[a] or self.tolerance[b]):
                continue
            ca, cb = sorted((self.cls[a], self.cls[b]))
            if (ca, cb) in allowed:
                out.append((a, b))
        return out

    def summary(self):
        cls = np.array(self.cls)
        tris = np.array([m.num_tris for m in self.meshes], dtype=np.int64)[np.array(self.mesh)]
        per_class = {CLASS_NAMES[c]: (int((cls == c).sum()), int(tris[cls == c].sum())) for c in range(len(CLASS_NAMES))}
        return dict(
            objects=len(self),
            assets=len(self.meshes),
            asset_triangles=int(sum(m.num_tris for m in self.meshes)),
            world_triangles=int(tris.sum()),
            per_class=per_class,
            **{k: self.meta[k] for k in ("nx", "ny", "floors", "detail", "size_m") if k in self.meta},
        )


# ----------------------------------------------------------------------------- assets
def _finish(parts):
    """Merge parts into one asset: centred in x/y, standing on z = 0."""
    V, T = shapes.merge(parts)
    lo, hi = V.min(0), V.max(0)
    return V - np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]]), T


def _vertical(plate):
    """plate_with_holes lies flat; stand it up: (x, y, z) -> (x, z, y)."""
    V, T = plate
    return np.ascontiguousarray(V[:, [0, 2, 1]]), np.ascontiguousarray(T[:, ::-1])


def _box(x0, x1, y0, y1, z0, z1, subdiv=1):
    return shapes.box((x1 - x0, y1 - y0, z1 - z0), center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)), subdiv=subdiv)


def _tool(rng, w, d, h, s, chambers=None, column=False):
    """A process tool: process module at the rear, front-end module at the front
    (local -y), chambers standing on top, a gas line across them."""
    body_h = h * rng.uniform(0.55, 0.7)
    d_body = d * 0.72
    y_body = 0.5 * (d - d_body)
    parts = [shapes.box((w, d_body, body_h), center=(0, y_body, body_h / 2), subdiv=4 * s)]
    d_front = d - d_body + 0.05
    front_h = body_h * rng.uniform(0.6, 0.9)
    parts.append(shapes.box((w * 0.85, d_front, front_h), center=(0, -d / 2 + d_front / 2, front_h / 2), subdiv=3 * s))
    n = int(chambers or rng.integers(2, 5))
    top = h - body_h + 0.05
    for k in range(n):
        r = min(w / (2.4 * n), d_body * 0.3) * rng.uniform(0.75, 1.0)
        cx = -w / 2 + (k + 0.5) * w / n
        cy = y_body + rng.uniform(-0.1, 0.1) * d_body
        hk = top if (k == 0 or column) else top * rng.uniform(0.5, 1.0)
        parts.append(shapes.cylinder(r, hk, seg=16 * s, stacks=2 * s, center=(cx, cy, body_h - 0.05 + hk / 2)))
    y_line = y_body + d_body * 0.4
    parts.append(shapes.pipe_run([(-w / 2 + 0.2, y_line, body_h + 0.02), (w / 2 - 0.2, y_line, body_h + 0.02)], 0.04, seg=8 * s))
    return _finish(parts)


def _pump(s):
    return _finish(
        [
            shapes.box((0.6, 1.2, 0.25), center=(0, 0, 0.125), subdiv=s),
            shapes.cylinder(0.22, 0.9, seg=12 * s, stacks=s, center=(0, -0.05, 0.45), axis=1),
            shapes.box((0.3, 0.3, 0.55), center=(0, 0.4, 0.5), subdiv=s),
            shapes.cylinder(0.05, 0.45, seg=8 * s, center=(0, -0.4, 0.675)),
        ]
    )


def _chiller(s):
    return _finish(
        [
            shapes.box((1.2, 2.0, 2.0), center=(0, 0, 1.0), subdiv=3 * s),
            shapes.cylinder(0.4, 0.25, seg=16 * s, center=(0, -0.5, 2.075)),
            shapes.cylinder(0.4, 0.25, seg=16 * s, center=(0, 0.5, 2.075)),
        ]
    )


def _cabinet(s):
    return _finish([shapes.box((0.8, 0.6, 2.1), center=(0, 0, 1.05), subdiv=2 * s), shapes.cylinder(0.1, 0.2, seg=12 * s, center=(0, 0, 2.15))])


def _tank(s):
    return _finish([shapes.cylinder(1.2, 3.0, seg=32 * s, stacks=4 * s, center=(0, 0, 1.5)), shapes.cylinder(0.3, 0.25, seg=16 * s, center=(0.5, 0, 3.075))])


def _ahu(s):
    return _finish(
        [
            shapes.box((2.4, 5.0, 2.4), center=(0, 0, 1.2), subdiv=4 * s),
            shapes.box((0.8, 0.8, 0.25), center=(0, -1.5, 2.475), subdiv=s),
            shapes.box((0.8, 0.8, 0.25), center=(0, 1.5, 2.475), subdiv=s),
        ]
    )


def _transformer(s):
    parts = [shapes.box((1.6, 2.2, 2.0), center=(0, 0, 1.0), subdiv=3 * s)]
    for k in range(6):  # cooling fins on both long sides
        y = -0.9 + k * 0.36
        parts.append(shapes.box((2.0, 0.05, 1.4), center=(0, y, 1.0), subdiv=s))
    for k in range(3):  # bushings
        parts.append(shapes.cylinder(0.08, 0.45, seg=12 * s, center=(-0.5 + 0.5 * k, 0, 2.175)))
    return _finish(parts)


def _switchgear(s):
    return _finish([shapes.box((0.8, 0.8, 2.3), center=(-1.6 + 0.8 * k, 0, 1.15), subdiv=2 * s) for k in range(5)])


def _stocker(s):
    return _finish(
        [
            shapes.box((3.0, 5.0, 4.0), center=(0, 0, 2.0), subdiv=4 * s),
            shapes.box((1.0, 0.4, 1.0), center=(-0.8, -2.6, 1.2), subdiv=s),
            shapes.box((1.0, 0.4, 1.0), center=(0.8, -2.6, 1.2), subdiv=s),
        ]
    )


def _cart(s):
    parts = [shapes.box((0.6, 1.0, 0.7), center=(0, 0, 0.14 + 0.35), subdiv=s)]
    for sx in (-0.22, 0.22):
        for sy in (-0.4, 0.4):
            parts.append(shapes.sphere(0.08, nu=8 * s, nv=4 * s, center=(sx, sy, 0.08)))
    return _finish(parts)


def _track(length):
    """Overhead-hoist track segment along x: twin rails with two cross ties."""
    parts = [shapes.box((length, 0.12, 0.2), center=(0, y, 0.1), subdiv=(8, 1, 1)) for y in (-0.25, 0.25)]
    parts += [shapes.box((0.3, 0.62, 0.2), center=(x, 0, 0.1)) for x in (-2.0, 2.0)]
    return _finish(parts)


def _assets(m, rng, detail):
    s = max(1, int(round(detail)))
    # --- structure (kept coarse: what matters is that it is there, with its openings)
    m.add_mesh("slab", shapes.plate_with_holes(0, G, 0, G, -SLAB_T, 0, max_cell=4.0))
    waffle = [(k + 0.25, k + 0.75, l + 0.25, l + 0.75) for k in range(1, 7) for l in range(1, 7)]
    m.add_mesh("slab_waffle", shapes.plate_with_holes(0, G, 0, G, -SLAB_T, 0, holes=waffle))
    m.add_mesh("slab_stair", shapes.plate_with_holes(0, G, 0, G, -SLAB_T, 0, holes=[(1, 4, 1, 7)], max_cell=4.0))
    m.add_mesh("slab_lift", shapes.plate_with_holes(0, G, 0, G, -SLAB_T, 0, holes=[(2.5, 5.5, 2.5, 5.5)], max_cell=4.0))
    risers = [(x - 0.25, x + 0.25, 3.75, 4.25) for x in RISER_X]
    m.add_mesh("slab_riser", shapes.plate_with_holes(0, G, 0, G, -SLAB_T, 0, holes=risers, max_cell=4.0))
    m.add_mesh("column", _box(-COL / 2, COL / 2, -COL / 2, COL / 2, 0, CLEAR_H))
    m.add_mesh("beam", _box(0, G, -BEAM_W / 2, BEAM_W / 2, -BEAM_D, 0))
    m.add_mesh("wall", _box(0, G, -WALL_T / 2, WALL_T / 2, 0, CLEAR_H))
    sleeves = [(x - 0.2, x + 0.2, 3.8, 4.2) for x in RISER_X] + [(3.4, 4.6, 0, 2.2)]  # four sleeves and a door
    m.add_mesh("wall_spine", _vertical(shapes.plate_with_holes(0, G, 0, CLEAR_H, -WALL_T / 2, WALL_T / 2, holes=sleeves)))
    m.add_mesh("flight", shapes.stair_flight(1.3, 4.0, 3.0, 15))
    m.add_mesh("landing_mid", _box(-1.4, 1.4, -0.7, 0.7, -0.2, 0))
    m.add_mesh("landing_floor", _box(-1.5, 1.5, -0.25, 0.25, -0.2, 0))
    m.add_mesh("shaft_side", _box(-0.1, 0.1, -1.7, 1.7, 0, CLEAR_H))
    m.add_mesh("shaft_back", _box(-1.5, 1.5, -0.1, 0.1, 0, CLEAR_H))
    m.add_mesh("shaft_door", _vertical(shapes.plate_with_holes(-1.5, 1.5, 0, CLEAR_H, -0.1, 0.1, holes=[(-0.6, 0.6, 0, 2.2)])))
    m.add_mesh("lift_car", shapes.on_floor(shapes.box((2.4, 2.4, 2.6), subdiv=4 * s)))
    # --- process tools
    big = [(4.4, 5.2, 3.2), (3.6, 4.6, 3.0), (5.0, 4.0, 3.4), (3.0, 5.5, 2.8), (4.0, 3.6, 3.1), (4.8, 5.0, 2.9), (3.2, 4.2, 3.3), (4.2, 4.8, 2.6)]
    small = [(2.0, 3.6, 2.6), (2.2, 4.4, 2.9), (1.8, 3.0, 2.4), (2.1, 4.0, 3.0), (1.6, 2.4, 2.5), (2.0, 5.0, 2.7)]
    for k, (w, d, h) in enumerate(big):
        m.add_mesh(f"tool_big_{k}", _tool(rng, w, d, h, s))
    for k, (w, d, h) in enumerate(small):
        m.add_mesh(f"tool_small_{k}", _tool(rng, w, d, h, s))
    # --- precision instruments: (w, d, h, own safety distance)
    precision = [(3.4, 4.7, 3.3, 1.2), (2.6, 4.0, 3.0, 1.0), (2.2, 3.2, 2.9, 0.8), (3.0, 4.4, 3.2, 1.0)]
    m.meta["precision_clearance"] = {}
    for k, (w, d, h, c) in enumerate(precision):
        m.add_mesh(f"precision_{k}", _tool(rng, w, d, h, s, chambers=2 + (k % 2), column=True))
        m.meta["precision_clearance"][f"precision_{k}"] = c
    for name in [n for n in m.mesh_names if n.startswith(("tool_", "precision_"))]:
        lo, hi = m.dims(name)
        depth = 1.5 if name.startswith("precision") else 1.0
        m.add_mesh(f"access:{name}", shapes.on_floor(shapes.box((hi[0] - lo[0], depth, 2.1))))
    # --- utilities, power, logistics
    m.add_mesh("pump", _pump(s))
    m.add_mesh("chiller", _chiller(s))
    m.add_mesh("gas_cabinet", _cabinet(s))
    m.add_mesh("tank", _tank(s))
    m.add_mesh("ahu", _ahu(s))
    m.add_mesh("transformer", _transformer(s))
    m.add_mesh("switchgear", _switchgear(s))
    m.add_mesh("stocker", _stocker(s))
    m.add_mesh("crate", shapes.on_floor(shapes.box((1.0, 1.0, 0.8), subdiv=s)))
    m.add_mesh("crate_small", shapes.on_floor(shapes.box((0.8, 0.8, 0.5), subdiv=s)))
    m.add_mesh("cart", _cart(s))
    m.add_mesh("egress", shapes.on_floor(shapes.box((7.5, 2.0, 2.2))))
    m.add_mesh("egress_spine", shapes.on_floor(shapes.box((7.5, 1.6, 2.2))))
    # --- supports
    rack = shapes.frame(length=7.5, width=2.4, height=3.0, tiers=2, bays=4, member=0.12)
    m.add_mesh("pipe_rack", shapes.moved(rack, shapes.yaw4(3, (-3.75, 1.2, 0))))  # along x, centred in x/y
    shelf = shapes.frame(length=6.0, width=1.2, height=2.4, tiers=3, bays=3, member=0.1)
    m.add_mesh("shelf_rack", shapes.moved(shelf, shapes.yaw4(0, (-0.6, -3.0, 0))))  # along y, centred
    m.add_mesh("hanger_track", _box(-0.04, 0.04, -0.04, 0.04, 0, CLEAR_H - 4.4))
    m.add_mesh("hanger_duct", _box(-0.04, 0.04, -0.04, 0.04, 0, CLEAR_H - 4.2))
    # --- pipes and ducts (centred, along x unless noted)
    for r in PIPE_R:
        for L in (8.0, 7.5):
            m.add_mesh(f"spool_{r}_{L}", shapes.cylinder(r, L, seg=16 * s, stacks=4, axis=0))
        m.add_mesh(f"riser_{r}", shapes.on_floor(shapes.cylinder(r, H, seg=16 * s, stacks=4)))
    # Hook-up lines: down from the tool through a waffle hole, then along +y under the slab
    # to the edge of the lot.  The line from hole row l runs at its own level, 0.15 m
    # below the next one, so the lines of one column form a stack of parallel pipes only
    # 70 mm apart (50 mm required): near-limit pairs, the expensive kind.
    for l in range(1, 7):
        drop, run = 1.0 + 0.15 * (6 - l), 6.5 - l
        m.add_mesh(f"hookup_{l}", shapes.pipe_run([(0, 0, 0), (0, 0, -drop), (0, run, -drop)], HOOKUP_R, seg=12 * s))
    for L in (8.0, 7.5):
        m.add_mesh(f"duct_{L}", shapes.box((L, 1.0, 0.6), subdiv=(8, 2, 2)))
        m.add_mesh(f"track_{L}", _track(L))


RISER_X = (2.0, 3.0, 5.0, 6.0)  # riser positions inside a spine cell (also the wall sleeve positions)
PIPE_R = (0.05, 0.08, 0.1)
HOOKUP_R = 0.04


# ----------------------------------------------------------------------------- layout
def _box_gap(lo, hi, Plo, Phi):
    """Distance between the box (lo, hi) and each of the boxes (Plo[k], Phi[k])."""
    g = np.maximum(np.maximum(Plo - hi, lo - Phi), 0.0)
    return np.sqrt((g * g).sum(-1))


def make_fab(nx=6, ny=4, floors=6, detail=1.0, seed=0, core_every=12, p_precision=0.15, hookups=0.6, keep_geometry=False):
    """Generate a plant of nx x ny structural bays (8 m each) and ``floors`` storeys.

    Row 0 of the bays is the service spine (stairs, lifts, risers); the rest is production
    area in a repeating pattern of bay / aisle / bay rows.  ``hookups`` is the fraction of
    the waffle holes under a tool that carry a hook-up line.  ``keep_geometry`` keeps the
    vertex and triangle arrays of the assets in ``model.geometry`` (for drawing the plant)."""
    if nx < 3 or ny < 3 or floors < 2:
        raise ValueError("make_fab: need at least 3 x 3 bays and 2 storeys")
    rng = np.random.default_rng(seed)
    m = FabModel(keep_geometry)
    m.meta.update(nx=nx, ny=ny, floors=floors, detail=detail, seed=seed, size_m=(nx * G, ny * G, floors * H))
    _assets(m, rng, detail)
    stair_cells = [i for i in range(0, nx, core_every)]
    lift_cells = [i + 1 for i in stair_cells if i + 1 < nx]
    riser_cells = [i for i in range(nx) if i not in stair_cells and i not in lift_cells]
    kind_of = lambda f: f % 3  # noqa: E731
    zf = lambda f: f * H  # noqa: E731
    T = lambda x, y, z, k=0: shapes.yaw4(k, (x, y, z))  # noqa: E731
    is_aisle = lambda j: (j - 1) % 3 == 1  # noqa: E731
    faces_up = lambda j: (j - 1) % 3 == 0  # front towards +y (the aisle is the next row)  # noqa: E731
    big = [n for n in m.mesh_names if n.startswith("tool_big")]
    small = [n for n in m.mesh_names if n.startswith("tool_small")]
    prec = [n for n in m.mesh_names if n.startswith("precision_")]

    # ---- structure
    slab_at = {}
    for f in range(floors + 1):
        for i in range(nx):
            for j in range(ny):
                name = "slab"
                if 0 < f < floors:
                    if j == 0:
                        name = "slab_stair" if i in stair_cells else "slab_lift" if i in lift_cells else "slab_riser"
                    elif kind_of(f) == CLEANROOM:
                        name = "slab_waffle"
                slab_at[(f, i, j)] = m.place(name, T(i * G, j * G, zf(f)), STRUCT, floor=f, tag="slab")
    for f in range(floors):
        for i in range(nx + 1):
            for j in range(ny + 1):
                m.place("column", T(i * G, j * G, zf(f)), STRUCT, floor=f)
        zb = zf(f + 1) - SLAB_T  # beams under the slab above
        for i in range(nx):
            for j in range(ny + 1):
                m.place("beam", T(i * G, j * G, zb), STRUCT, floor=f)
        for i in range(nx + 1):
            for j in range(ny):
                m.place("beam", T(i * G, j * G, zb, 1), STRUCT, floor=f)
        for i in range(nx):
            m.place("wall", T(i * G, 0.0, zf(f)), STRUCT, floor=f)
            m.place("wall", T(i * G, ny * G, zf(f)), STRUCT, floor=f)
            m.place("wall_spine", T(i * G, G, zf(f)), STRUCT, floor=f)
        for j in range(ny):
            m.place("wall", T(0.0, j * G, zf(f), 1), STRUCT, floor=f)
            m.place("wall", T(nx * G, j * G, zf(f), 1), STRUCT, floor=f)

    # ---- stairs: two flights and a mid landing per storey, inside the slab openings
    m.meta["stairs"] = []
    for i in stair_cells:
        x0 = i * G
        for f in range(floors - 1):
            a = m.place("flight", T(x0 + 1.1, 1.5, zf(f)), STRUCT, floor=f, tag="stair")
            m.place("landing_mid", T(x0 + 2.5, 6.2, zf(f) + 3.0), STRUCT, floor=f, tag="stair")
            m.place("flight", T(x0 + 3.9, 5.5, zf(f) + 3.0, 2), STRUCT, floor=f, tag="stair")
            m.place("landing_floor", T(x0 + 2.5, 1.25, zf(f + 1)), STRUCT, floor=f + 1, tag="stair")
            m.meta["stairs"].append(dict(cell=i, floor=f, flight_up=a))

    # ---- lifts: shaft walls on every storey, guide rails over the full height, one car
    m.meta["lifts"] = []
    rail_h = floors * H - SLAB_T - 0.2
    m.add_mesh("rail", _box(-0.05, 0.05, -0.05, 0.05, 0, rail_h))
    for i in lift_cells:
        x0 = i * G
        for f in range(floors):
            m.place("shaft_side", T(x0 + 2.4, 4.0, zf(f)), STRUCT, floor=f, tag="shaft")
            m.place("shaft_side", T(x0 + 5.6, 4.0, zf(f)), STRUCT, floor=f, tag="shaft")
            m.place("shaft_back", T(x0 + 4.0, 2.4, zf(f)), STRUCT, floor=f, tag="shaft")
            m.place("shaft_door", T(x0 + 4.0, 5.6, zf(f)), STRUCT, floor=f, tag="shaft")
        m.place("rail", T(x0 + 2.55, 4.0, 0.1), STRUCT, tag="rail")
        m.place("rail", T(x0 + 5.45, 4.0, 0.1), STRUCT, tag="rail")
        car = m.place("lift_car", T(x0 + 4.0, 4.0, 0.3), MOVER, tag="lift_car")
        m.meta["lifts"].append(dict(cell=i, car=car, x=x0 + 4.0, y=4.0, z_min=0.3, z_max=floors * H - SLAB_T - 2.6 - 0.3))

    # ---- risers through the slab openings of the spine, branches through the wall sleeves
    m.meta["risers"] = []
    branch_len = ny * G - 5.0
    for i in riser_cells:
        for xr in RISER_X:
            if rng.random() > 0.75:
                continue  # a spare opening
            r = float(rng.choice(PIPE_R))
            g = m.new_group()
            x = i * G + xr
            seg_ids = [m.place(f"riser_{r}", T(x, 4.0, 0.5 + k * H), PIPE, group=g, tag="riser") for k in range(floors - 1)]
            rb = min(r, 0.08)
            if not m.has(f"branch_{rb}"):
                m.add_mesh(f"branch_{rb}", shapes.cylinder(rb, branch_len, seg=16, stacks=8, axis=1))
            branches = []
            for f in range(floors):
                if kind_of(f) == SUBFAB:
                    b = m.place(f"branch_{rb}", T(x, 4.0 + branch_len / 2, zf(f) + 4.0), PIPE, group=g, floor=f, tag="branch")
                    branches.append(dict(id=b, floor=f, cell=i))
            m.meta["risers"].append(dict(group=g, radius=r, x=x, segments=seg_ids, branches=branches, cell=i))
        for f in range(floors):
            m.place("egress_spine", T(i * G + 4.0, 6.6, zf(f)), ACCESS, zone=f + 1, floor=f, tag="egress")

    # ---- pass 1: precision instruments (everything else has to keep its distance from them)
    sweeps = [(np.array([L["x"] - 1.2, L["y"] - 1.2, 0.0]), np.array([L["x"] + 1.2, L["y"] + 1.2, floors * H])) for L in m.meta["lifts"]]
    bay_lots = [(f, i, j) for f in range(floors) for j in range(1, ny) if not is_aisle(j) for i in range(nx)]
    planned = {}
    P, Plo, Phi = [], [], []

    def box_of(name, xf):
        lo, hi = m.dims(name)
        c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
        wc = xf[:3, :3] @ c + xf[:3, 3]
        r = np.abs(xf[:3, :3]) @ h
        return wc - r, wc + r

    def tool_pose(name, cx, f, j, depth):
        """Placement of a tool in its lot, front (local -y) towards the aisle, with the
        work area of the given depth between the front and the aisle."""
        lo, hi = m.dims(name)
        y_lot = j * G
        if faces_up(j):
            front = y_lot + G - 0.25 - depth
            return T(cx, front + lo[1], zf(f), 2), T(cx, front + depth / 2, zf(f)), front
        front = y_lot + 0.25 + depth
        return T(cx, front - lo[1], zf(f)), T(cx, front - depth / 2, zf(f)), front

    def plan_precision(name, f, i, j, check_lift=True):
        xf = tool_pose(name, i * G + 4.0, f, j, 1.5)[0]
        lo, hi = box_of(name, xf)
        if check_lift and any(_box_gap(lo, hi, s0[None], s1[None])[0] < D_LIFT + 0.5 for s0, s1 in sweeps):
            return False
        planned[(f, i, j)] = name
        P.append((m._mesh_index[name], xf))
        Plo.append(lo)
        Phi.append(hi)
        return True

    # One deliberately marginal placement: an instrument a few metres from a lift shaft,
    # on a storey high enough that the parked car is far away.  It is fine while the car
    # rests at the bottom and violated whenever the car passes: the dynamic cross-floor case.
    m.meta["lift_sensitive"] = None
    if lift_cells and floors >= 5:
        plan_precision(prec[1], 4, lift_cells[0], 1, check_lift=False)
        m.meta["lift_sensitive"] = (4, lift_cells[0], 1)
    for f, i, j in bay_lots:
        if kind_of(f) == CLEANROOM and (f, i, j) not in planned and rng.random() < p_precision:
            plan_precision(prec[int(rng.integers(len(prec)))], f, i, j)
    Plo = np.array(Plo).reshape(-1, 3)
    Phi = np.array(Phi).reshape(-1, 3)
    m.meta["field_limited"] = 0

    def field_ok(name, xf, radius):
        """May this object stand here, given its field distance to every precision
        instrument (on any storey)?  Far away is decided on boxes; close to the limit the
        exact mesh distance decides, so the plant ends up with equipment standing just
        outside the limit, the way a space-constrained layout does."""
        if not P:
            return True
        lo, hi = box_of(name, xf)
        gap = _box_gap(lo, hi, Plo, Phi)
        if (gap > radius + 0.3).all():
            return True
        if (gap < radius - 1.5).any():
            return False
        mesh = m.meshes[m._mesh_index[name]]
        for k in np.nonzero(gap <= radius + 0.3)[0]:
            if pair_distance(mesh, xf, m.meshes[P[k][0]], P[k][1])["dist"] <= radius + 0.02:
                return False
        m.meta["field_limited"] += 1
        return True

    def yawed(x, y, z, angle):
        return shapes.xform((x, y, z), (0.0, 0.0, angle))

    # ---- pass 2: the production area
    def place_tool(name, cls, cx, f, j, lot, clearance=0.0, depth=1.0, yaw=0.0):
        lo, hi = m.dims(name)
        y_lot = j * G
        zone = f + 1
        xf, acc, front = tool_pose(name, cx, f, j, depth)
        if yaw:  # turn the tool together with its work area about the centre of its footprint
            blo, bhi = box_of(name, xf)
            pivot = np.eye(4)
            pivot[:2, 3] = 0.5 * (blo[:2] + bhi[:2])
            unpivot = np.eye(4)
            unpivot[:2, 3] = -pivot[:2, 3]
            turn = pivot @ shapes.xform(rpy=(0.0, 0.0, yaw)) @ unpivot
            xf, acc = turn @ xf, turn @ acc
            lot["rotated"] = True
        tid = m.place(name, xf, cls, clearance=clearance, zone=zone, floor=f)
        aid = m.place(f"access:{name}", acc, ACCESS, zone=zone, floor=f, tag="access")
        # hook-up lines through the waffle holes under the footprint
        i0 = int(cx // G)
        lines = []
        for k in range(1, 7):
            for l in range(1, 7):
                hx, hy = i0 * G + k + 0.5, y_lot + l + 0.5
                q = xf[:2, :2].T @ (np.array([hx, hy]) - xf[:2, 3])  # the hole in the tool's own frame
                if lo[0] + 0.15 < q[0] < hi[0] - 0.15 and lo[1] + 0.15 < q[1] < hi[1] - 0.15 and rng.random() < hookups:
                    lines.append(m.place(f"hookup_{l}", T(hx, hy, zf(f)), PIPE, floor=f, tag="hookup"))
        lot.setdefault("tools", []).append(dict(id=tid, access=aid, hookups=lines, name=name, cls=cls, x=cx, front=front))
        # What this tool is meant to touch: its work area, its lines, the slab under it.
        m.contacts.append((tid, aid))
        m.contacts.extend((tid, k) for k in lines)
        m.contacts.append((slab_at[(f, i0, j)], tid))
        return tid

    for f in range(floors):
        kind, z, zone = kind_of(f), zf(f), f + 1
        for j in range(1, ny):
            y0 = j * G
            run_groups = {}
            for i in range(nx):
                x0 = i * G
                lot = dict(floor=f, cell=(i, j), kind=KIND_NAMES[kind], aisle=is_aisle(j), content="empty")
                m.lots.append(lot)
                end = -1 if i == 0 else 1 if i == nx - 1 else 0  # shortened pieces next to the end walls
                L = 8.0 if end == 0 else 7.5
                cx_run = x0 + 4.0 - 0.25 * end
                if is_aisle(j):
                    lot["egress"] = None
                    if kind == SUBFAB:
                        lot["content"] = "pipe rack"
                        m.place("pipe_rack", T(x0 + 4.0, y0 + 2.2, z), SUPPORT, zone=zone, floor=f)
                        for t, tier_z in enumerate((1.5, 3.0)):
                            for k, yo in enumerate((1.5, 1.9, 2.5, 2.9)):
                                key = (t, k)
                                if key not in run_groups:
                                    run_groups[key] = (m.new_group(), float(rng.choice(PIPE_R)))
                                g, r = run_groups[key]
                                m.place(f"spool_{r}_{L}", T(cx_run, y0 + yo, z + tier_z + r), PIPE, group=g, zone=zone, floor=f, tag="pipe")
                        lot["egress"] = m.place("egress", T(x0 + 4.0, y0 + 5.5, z), ACCESS, zone=zone, floor=f)
                    elif kind == CLEANROOM:
                        lot["content"] = "aisle"
                        lot["track"] = m.place(f"track_{L}", T(cx_run, y0 + 4.0, z + 4.2), AMHS, zone=zone, floor=f, tag="oht_track")
                        for dx in (-2.0, 2.0):
                            m.place("hanger_track", T(cx_run + dx, y0 + 4.0, z + 4.4), SUPPORT, zone=zone, floor=f, tag="hanger")
                        lot["egress"] = m.place("egress", T(x0 + 4.0, y0 + 4.0, z), ACCESS, zone=zone, floor=f)
                        lot["carts"] = [
                            m.place("cart", yawed(x0 + cx, y0 + 1.6, z, rng.uniform(0, 2 * np.pi)), MISC, zone=zone, floor=f)
                            for cx in (2.5, 5.5)
                            if rng.random() < 0.35
                        ]
                    else:
                        lot["content"] = "duct"
                        if "duct" not in run_groups:
                            run_groups["duct"] = (m.new_group(), 0.0)
                        m.place(f"duct_{L}", T(cx_run, y0 + 4.0, z + 3.9), PIPE, group=run_groups["duct"][0], zone=zone, floor=f, tag="duct")
                        for dx in (-2.0, 2.0):
                            m.place("hanger_duct", T(cx_run + dx, y0 + 4.0, z + 4.2), SUPPORT, zone=zone, floor=f, tag="hanger")
                        lot["egress"] = m.place("egress", T(x0 + 4.0, y0 + 4.0, z), ACCESS, zone=zone, floor=f)
                    continue

                u = rng.random()
                if kind == CLEANROOM:
                    if (f, i, j) in planned:
                        name = planned[(f, i, j)]
                        lot["content"] = "precision"
                        place_tool(name, PRECISION, x0 + 4.0, f, j, lot, clearance=m.meta["precision_clearance"][name], depth=1.5)
                    elif u < 0.5:
                        lot["content"] = "tool"
                        # away from the walls some tools stand at an angle (as-built is never all square)
                        inner = 0 < i < nx - 1 and 1 < j < ny - 1
                        yaw = float(rng.uniform(-0.2, 0.2)) if inner and rng.random() < 0.4 else 0.0
                        place_tool(big[int(rng.integers(len(big)))], TOOL, x0 + 4.0, f, j, lot, yaw=yaw)
                    elif u < 0.8:
                        lot["content"] = "two tools"  # set exactly 0.6 m apart: at the limit, not beyond it
                        na, nb = (small[int(rng.integers(len(small)))] for _ in range(2))
                        wa, wb = (m.dims(n)[1][0] - m.dims(n)[0][0] for n in (na, nb))
                        xa = x0 + 4.0 - (wa + 0.6 + wb) / 2 + wa / 2
                        place_tool(na, TOOL, xa, f, j, lot)
                        place_tool(nb, TOOL, xa + wa / 2 + 0.6 + wb / 2, f, j, lot)
                    elif u < 0.86:
                        lot["content"] = "stocker"
                        lot["stocker"] = m.place("stocker", T(x0 + 4.0, y0 + 4.0, z), AMHS, zone=zone, floor=f)
                    else:
                        lot["content"] = "storage"
                        lot["crates"] = []
                        for cx in (2.0, 4.0, 6.0):
                            for cy in (2.5, 5.5):
                                if rng.random() < 0.6:
                                    a = rng.uniform(0, 2 * np.pi)
                                    lot["crates"].append(m.place("crate", yawed(x0 + cx, y0 + cy, z, a), MISC, zone=zone, floor=f))
                                    if rng.random() < 0.4:
                                        lot["crates"].append(m.place("crate", yawed(x0 + cx, y0 + cy, z + 0.8, a), MISC, zone=zone, floor=f))
                elif kind == SUBFAB:
                    sets = [
                        ("pumps", "pump", [(cx, cy) for cx in (2.0, 4.0, 6.0) for cy in (2.5, 5.5)]),
                        ("chillers", "chiller", [(2.5, 4.0), (5.5, 4.0)]),
                        ("gas cabinets", "gas_cabinet", [(1.6, 2.0), (3.2, 2.0), (4.8, 2.0), (6.4, 2.0)]),
                        ("tank", "tank", [(4.0, 4.0)]),
                    ]
                    content, name, spots = sets[0 if u < 0.55 else 1 if u < 0.75 else 2 if u < 0.9 else 3]
                    ids = []
                    for cx, cy in spots:
                        xf = yawed(x0 + cx, y0 + cy, z, rng.uniform(0, 2 * np.pi))
                        if field_ok(name, xf, D_VIBRATION):
                            ids.append(m.place(name, xf, UTILITY, zone=zone, floor=f))
                    if ids:
                        lot["content"] = content
                        lot["utility"] = ids
                else:  # plenum
                    done = False
                    if u < 0.3 and field_ok("ahu", T(x0 + 4.0, y0 + 4.0, z), D_VIBRATION):
                        lot["content"] = "air handler"
                        lot["utility"] = [m.place("ahu", T(x0 + 4.0, y0 + 4.0, z), UTILITY, zone=zone, floor=f)]
                        done = True
                    elif 0.3 <= u < 0.45 and field_ok("transformer", T(x0 + 4.0, y0 + 4.0, z), D_EMI):
                        lot["content"] = "transformer"
                        lot["power"] = [m.place("transformer", T(x0 + 4.0, y0 + 4.0, z), POWER, zone=zone, floor=f)]
                        done = True
                    elif 0.45 <= u < 0.6 and field_ok("switchgear", T(x0 + 4.0, y0 + 4.0, z), D_EMI):
                        lot["content"] = "switchgear"
                        lot["power"] = [m.place("switchgear", T(x0 + 4.0, y0 + 4.0, z), POWER, zone=zone, floor=f)]
                        done = True
                    if not done and u < 0.9:
                        lot["content"] = "shelving"
                        lot["rack"] = m.place("shelf_rack", T(x0 + 4.0, y0 + 4.0, z), SUPPORT, zone=zone, floor=f)
                        lot["crates"] = []
                        for tier_z in (0.8, 1.6, 2.4):
                            for cy in (-2.95, -1.0, 1.0, 2.95):  # on the cross beams of the rack
                                if rng.random() < 0.5:
                                    lot["crates"].append(m.place("crate_small", T(x0 + 4.0, y0 + 4.0 + cy, z + tier_z), MISC, zone=zone, floor=f))
    return m


# ----------------------------------------------------------------------------- ground truth
def inject_violations(model):
    """Break a clean plant in known ways.  Works on ``model`` in place (pass a copy) and
    returns (expected, moved_ids, added_ids): the pairs the checker has to report, with
    their status, and which placements changed (so the same edit can be replayed through
    Scene.move)."""
    m = model
    expected, moved, added = [], [], []
    used_lots = set()

    def expect(a, b, status, why, distance=None):
        expected.append(dict(a=min(a, b), b=max(a, b), status=status, why=why, distance=distance))

    def set_xf(i, xf):
        m.xf[i] = np.array(xf, dtype=np.float64)
        moved.append(i)

    def add(name, xf, cls, **kw):
        i = m.place(name, xf, cls, **kw)
        added.append(i)
        return i

    def lots(pred):
        return [L for k, L in enumerate(m.lots) if k not in used_lots and pred(L)]

    def take(L):
        used_lots.add(m.lots.index(L))
        return L

    T = lambda x, y, z, k=0: shapes.yaw4(k, (x, y, z))  # noqa: E731
    by_cell = {(L["floor"], L["cell"]): L for L in m.lots}

    # 1. a cart pushed into a tool: hard clash with the tool and with its work area
    # (scenarios 1 and 8 are written for tools that stand square to the grid)
    for L in lots(lambda L: L["content"] == "tool" and not L["aisle"] and not L.get("rotated")):
        f, (i, j) = L["floor"], L["cell"]
        aisle = by_cell.get((f, (i, j + 1 if (j - 1) % 3 == 0 else j - 1)))
        if aisle and aisle.get("carts"):
            t = take(L)["tools"][0]
            cart = aisle["carts"][0]
            sign = 1.0 if (j - 1) % 3 == 0 else -1.0  # direction from the tool towards the aisle
            set_xf(cart, T(t["x"], t["front"] + sign * 0.2, f * H))  # 0.3 m into the tool, 0.7 m into the work area
            expect(cart, t["id"], "HARD", "cart pushed into a tool")
            expect(cart, t["access"], "HARD", "cart standing in the tool's work area")
            break

    # 2. two tools closer than the service distance
    for L in lots(lambda L: L["content"] == "two tools"):
        a, b = take(L)["tools"]
        alo, ahi = m.world_box(a["id"])
        blo, bhi = m.world_box(b["id"])
        shift = (blo[0] - ahi[0]) - 0.4
        X = m.xf[b["id"]].copy()
        X[0, 3] -= shift
        set_xf(b["id"], X)
        expect(a["id"], b["id"], "CLEARANCE", "tools 0.4 m apart, 0.6 m required", 0.4)
        break

    # 3. a pump moved to right below a precision instrument on the next storey
    for L in lots(lambda L: L["content"] == "precision" and (L["floor"],) + tuple(L["cell"]) != m.meta.get("lift_sensitive")):
        f, cell = L["floor"], L["cell"]
        below = [P for P in m.lots if P["floor"] == f - 1 and P["content"] == "pumps"]
        if not below:
            continue
        t = take(L)["tools"][0]
        pump = below[0]["utility"][0]
        used_lots.add(m.lots.index(below[0]))
        plo, phi = m.world_box(t["id"])
        hp = m.dims("pump")[1][2]
        set_xf(pump, T(0.5 * (plo[0] + phi[0]), 0.5 * (plo[1] + phi[1]), (f - 1) * H))
        expect(pump, t["id"], "CLEARANCE", "vibration source under a precision instrument, through the slab", H - hp)
        break

    # 4. risers: one moved out of its slab opening, one moved to 10 mm from the opening edge
    risers = [R for R in m.meta["risers"] if len(R["segments"]) >= 2]
    if len(risers) >= 2:
        R = risers[0]
        seg = R["segments"][0]
        X = m.xf[seg].copy()
        X[1, 3] += 0.5
        set_xf(seg, X)
        slab = _slab_id(m, 1, R["cell"], 0)
        expect(seg, slab, "HARD", "riser passes through the slab beside its opening")
        R = risers[1]
        seg = R["segments"][1]
        X = m.xf[seg].copy()
        X[1, 3] += 0.25 - R["radius"] - 0.010
        set_xf(seg, X)
        slab = _slab_id(m, 2, R["cell"], 0)
        expect(seg, slab, "CLEARANCE", "riser 10 mm from the edge of the slab opening, 25 mm required", 0.010)

    # 5. a branch pipe moved off its wall sleeve
    branches = [(R, B) for R in m.meta["risers"][2:] for B in R["branches"]]
    if branches:
        R, B = branches[0]
        X = m.xf[B["id"]].copy()
        X[0, 3] += 0.5
        set_xf(B["id"], X)
        wall = _find(m, "wall_spine", B["floor"], (B["cell"] * G, G))
        expect(B["id"], wall, "HARD", "pipe passes through the wall beside its sleeve")

    # 6. a tool parked in a stairwell
    cands = [S for S in m.meta["stairs"] if S["floor"] % 3 == CLEANROOM]
    two = lots(lambda L: L["content"] == "two tools")
    two = [L for L in two if (m.dims(L["tools"][0]["name"])[1][1] - m.dims(L["tools"][0]["name"])[0][1]) <= 3.7]
    if cands and two:
        S = cands[0]
        t = take(two[0])["tools"][0]
        w = m.dims(t["name"])[1][0] - m.dims(t["name"])[0][0]
        # over the opening, across the first flight, clear of the second flight and the landings
        set_xf(t["id"], T(S["cell"] * G + 2.4 - w / 2, 3.5, S["floor"] * H))
        expect(t["id"], S["flight_up"], "HARD", "equipment standing in a stair flight")

    # 7. the same tool placed twice
    for L in lots(lambda L: L["content"] == "tool"):
        t = take(L)["tools"][0]
        dup = add(t["name"], m.xf[t["id"]], TOOL, zone=L["floor"] + 1, floor=L["floor"], tag="duplicate")
        expect(t["id"], dup, "HARD", "duplicate object")
        break

    # 8. a crate set down against a tool (touching, where 0.1 m is required)
    stores = [L for L in m.lots if L["content"] == "storage" and L.get("crates") and L["kind"] == "cleanroom"]
    for L in lots(lambda L: L["content"] == "tool" and not L.get("rotated")
                  and (m.world_box(L["tools"][0]["id"])[1][0] - m.world_box(L["tools"][0]["id"])[0][0]) <= 4.5):
        if not stores:
            break
        t = take(L)["tools"][0]
        crate = stores[0]["crates"][-1]  # the last one placed has nothing on top of it
        lo, hi = m.world_box(t["id"])
        set_xf(crate, T(hi[0] + 0.5, 0.5 * (lo[1] + hi[1]) + 0.3, L["floor"] * H))
        expect(crate, t["id"], "CONTACT", "crate touching a tool")
        break

    # 9. something left in an escape route: standing on the floor, and hanging in mid-air
    egress = [L for L in m.lots if L.get("egress") is not None and L["kind"] == "plenum"]
    if len(egress) >= 2:
        L = egress[0]
        f, (i, j) = L["floor"], L["cell"]
        c = add("crate", T(i * G + 4.0, j * G + 4.0, f * H), MISC, zone=f + 1, floor=f, tag="left in escape route")
        expect(c, L["egress"], "HARD", "crate standing in an escape route")
        L = egress[1]
        f, (i, j) = L["floor"], L["cell"]
        c = add("crate_small", T(i * G + 4.0, j * G + 4.0, f * H + 1.0), MISC, zone=f + 1, floor=f, tag="hanging in escape route")
        expect(c, L["egress"], "CONTAINED", "object entirely inside an escape route volume")
    return expected, moved, added


def _find(m, name, floor, xy):
    mi = m._mesh_index[name]
    for k in range(len(m)):
        if m.mesh[k] == mi and m.floor[k] == floor and abs(m.xf[k][0, 3] - xy[0]) < 1e-9 and abs(m.xf[k][1, 3] - xy[1]) < 1e-9:
            return k
    raise KeyError((name, floor, xy))


def _slab_id(m, floor, i, j):
    for k in range(len(m)):
        if m.tag[k] == "slab" and m.floor[k] == floor and abs(m.xf[k][0, 3] - i * G) < 1e-9 and abs(m.xf[k][1, 3] - j * G) < 1e-9:
            return k
    raise KeyError((floor, i, j))


SIZES = {
    # Generator arguments by name. Use FabModel.summary() for object counts.
    # XS is a small plant for quick trials.
    "XS": dict(nx=4, ny=4, floors=3, detail=1),
    "S": dict(nx=6, ny=4, floors=6, detail=1),
    "M": dict(nx=14, ny=7, floors=9, detail=2),
    "L": dict(nx=20, ny=10, floors=12, detail=4),
    "XL": dict(nx=30, ny=16, floors=15, detail=4),
}


def perturb(model, fraction=0.03, max_shift=0.4, seed=1):
    """An 'as-built' or 'mid-edit' version of the plant: a random share of the movable
    objects is shifted (and turned a little) at random.  Unlike inject_violations() there
    is no hand-written list of expected results; this variant is for differential tests
    (two implementations must agree on it) and for timing the checker on a plant that
    really has many clashes.  Works on ``model`` in place; returns the ids it moved."""
    rng = np.random.default_rng(seed)
    cls = np.array(model.cls)
    movable = np.nonzero((cls != STRUCT) & (cls != ACCESS))[0]
    ids = rng.choice(movable, size=max(1, int(round(fraction * len(movable)))), replace=False)
    for i in ids:
        d = np.eye(4)
        d[:3, 3] = [rng.uniform(-max_shift, max_shift), rng.uniform(-max_shift, max_shift), rng.uniform(-0.05, 0.05) if rng.random() < 0.3 else 0.0]
        turn = shapes.xform(rpy=(0.0, 0.0, rng.normal(0.0, 0.05)))
        X = model.xf[i]
        c = np.eye(4)
        c[:3, 3] = X[:3, 3]
        uc = np.eye(4)
        uc[:3, 3] = -X[:3, 3]
        model.xf[i] = d @ c @ turn @ uc @ X
    return [int(i) for i in ids]


def make_soup(n=20000, spacing=3.0, detail=4.0, seed=0, clearance=0.3):
    """The opposite of a tidy plant: ``n`` pieces of equipment at random positions and
    random orientations, on average one per spacing^3 metres, every pair required to
    keep ``clearance`` apart.  Nothing is axis-aligned with anything, bounding boxes
    overlap heavily and a large share of the pairs really collide: a stress test for the
    narrow phase, not a model of a real plant."""
    rng = np.random.default_rng(seed)
    m = FabModel()
    _assets(m, rng, detail)
    names = [k for k in m.mesh_names if k.startswith(("tool_", "precision_"))] + ["pump", "chiller", "tank", "ahu", "transformer", "stocker", "pipe_rack", "spool_0.1_8.0", "hookup_1", "flight"]
    m.rules = [(0, 0, clearance, Policy.CHECK, False)]
    side = spacing * n ** (1.0 / 3.0)
    for _ in range(n):
        X = shapes.random_rotation(rng)
        X[:3, 3] = rng.uniform(0.0, side, 3)
        m.place(names[int(rng.integers(len(names)))], X, 0)
    m.meta.update(nx=0, ny=0, floors=0, detail=detail, seed=seed, size_m=(side, side, side))
    return m
