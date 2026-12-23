"""Shared helpers for the scene-level tests."""
import numpy as np

import fabclash as fc
from fabclash import shapes

CHECK, IGNORE, ALLOW = fc.Policy.CHECK, fc.Policy.IGNORE, fc.Policy.ALLOW_CONTACT
S_CLEARANCE, S_CONTACT, S_HARD, S_CONTAINED, S_UNKNOWN = 1, 2, 3, 4, 5

# class-pair rules used by the random scenes: (class_a, class_b, clearance, policy, same_zone_only)
RULES = [
    (0, 0, 0.00, CHECK, False),
    (0, 1, 0.10, CHECK, False),
    (0, 2, 0.00, ALLOW, False),
    (0, 3, 0.00, IGNORE, False),
    (1, 1, 0.30, CHECK, True),
    (1, 2, 0.05, CHECK, False),
    (1, 3, 0.00, CHECK, False),
    (2, 2, 0.00, ALLOW, False),
    (2, 3, 0.15, CHECK, False),
    (3, 3, 0.00, IGNORE, False),
]


def asset_library(rng, res=1.0):
    """A handful of small closed meshes (kept light so the O(n*m) reference stays affordable)."""
    lib = [
        shapes.box(rng.uniform(0.4, 1.5, 3), subdiv=max(1, int(2 * res))),
        shapes.box(rng.uniform(0.2, 2.5, 3)),
        shapes.cylinder(rng.uniform(0.2, 0.6), rng.uniform(0.5, 2.5), seg=int(12 * res), stacks=2),
        shapes.cylinder(0.08, 3.0, seg=int(8 * res), axis=0),
        shapes.torus(rng.uniform(0.6, 1.0), rng.uniform(0.12, 0.25), nu=int(16 * res), nv=int(8 * res)),
        shapes.sphere(rng.uniform(0.3, 0.7), nu=int(12 * res), nv=int(6 * res)),
        shapes.merge([shapes.box((0.4, 0.4, 0.4)), shapes.sphere(0.2, nu=8, nv=4, center=(1.2, 0, 0))]),  # two components
    ]
    return [fc.Mesh(V, T) for V, T in lib]


class Model:
    """Python-side description of a scene, so that an identical scene can be rebuilt
    from scratch at any time (that is what the incremental path is compared against)."""

    def __init__(self, meshes, rules=RULES):
        self.meshes = meshes
        self.rules = rules
        self.items = []  # [mesh index, 4x4, cls, clearance, group, zone]

    def add(self, mesh, xf, cls=0, clearance=0.0, group=0, zone=0):
        self.items.append([int(mesh), np.array(xf, dtype=float), int(cls), float(clearance), int(group), int(zone)])
        return len(self.items) - 1

    def build(self):
        s = fc.Scene()
        for m in self.meshes:
            s.add_mesh(m)
        for r in self.rules:
            s.set_rule(*r)
        if self.items:
            s.add_instances(
                np.array([it[0] for it in self.items], dtype=np.uint32),
                np.array([it[1] for it in self.items]),
                np.array([it[2] for it in self.items], dtype=np.uint32),
                np.array([it[3] for it in self.items]),
                np.array([it[4] for it in self.items], dtype=np.uint32),
                np.array([it[5] for it in self.items], dtype=np.uint32),
            )
        return s


def random_model(rng, n, spread, res=1.0):
    model = Model(asset_library(rng, res))
    for _ in range(n):
        X = shapes.random_rotation(rng)
        X[:3, 3] = rng.uniform(-spread, spread, 3) + np.array([200.0, -150.0, 30.0])  # away from the origin on purpose
        model.add(
            rng.integers(len(model.meshes)),
            X,
            cls=rng.integers(0, 4),
            clearance=rng.choice([0.0, 0.0, 0.0, 0.05, 0.25]),
            group=rng.choice([0, 0, 0, 0, 1, 2]),
            zone=rng.choice([0, 1, 2]),
        )
    return model


def clash_map(cl):
    return {
        (int(a), int(b)): (int(s), float(d), bool(e), float(r))
        for a, b, s, d, e, r in zip(cl["a"], cl["b"], cl["status"], cl["distance"], cl["exact"], cl["required"])
    }


def assert_same_clashes(got, ref, tol=1e-9, what=""):
    """Same violating pairs, same verdicts, and the same distances wherever both are exact."""
    gk, rk = set(got), set(ref)
    assert gk == rk, (what, "only in got", sorted(gk - rk)[:5], "only in ref", sorted(rk - gk)[:5])
    for k in got:
        gs, gd, ge, gr = got[k]
        rs, rd, re_, rr = ref[k]
        assert gs == rs, (what, k, "status", gs, rs, gd, rd)
        assert gr == rr, (what, k, "required", gr, rr)
        if ge and re_:
            assert abs(gd - rd) <= tol, (what, k, "distance", gd, rd)
        elif re_:
            assert gd >= rd - tol, (what, k, "upper bound below the true distance", gd, rd)
