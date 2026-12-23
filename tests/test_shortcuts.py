"""The two plant-wide shortcuts (projection slab on the tree nodes, reuse of clearance
results within one scan) must not change the answer.

Each random scene is scanned with both off, each alone and both on; the lists of
violations must be identical and the distances must agree to rounding.  Some seeds are
also compared with the brute-force reference, which shares none of the broad phase.
"""
import numpy as np
import pytest

import fabclash as fc
from fabclash import shapes


def _rows(s):
    c = s.clashes()
    return sorted((int(a), int(b), int(st)) for a, b, st in zip(c["a"], c["b"], c["status"]))


def _dist(s):
    c = s.clashes()
    return {(int(a), int(b)): float(d) for a, b, d in zip(c["a"], c["b"], c["distance"])}


def _compare(s, o, reference=False):
    o.use_projection = o.reuse_clearance = False
    s.check_all(o)
    base, dbase = _rows(s), _dist(s)
    projected = reused = 0
    for proj, reuse in ((True, False), (False, True), (True, True)):
        o.use_projection, o.reuse_clearance = proj, reuse
        st = s.check_all(o)
        projected += bool(st["projected"])
        reused += int(st["reused"])
        assert st["evaluated"] + st["reused"] == st["candidates"]
        assert _rows(s) == base, (proj, reuse)
        got = _dist(s)
        for k, d in dbase.items():
            if np.isfinite(d):
                assert abs(d - got[k]) <= 1e-12
    if reference:
        ref = s.check_all_reference(o)
        assert sorted((int(a), int(b), int(st)) for a, b, st in zip(ref["a"], ref["b"], ref["status"])) == base
    return len(base), projected, reused


@pytest.mark.parametrize("seed", range(6))
def test_projection_slab_on_random_diagonal_runs(seed):
    # Long thin members mostly along one diagonal (what the slab is for), some in other
    # directions, boxes, individual clearances and tolerances; near the origin and far from it.
    rng = np.random.default_rng(seed)
    big = [0.0, 300.0, 30000.0][seed % 3]
    s = fc.Scene()
    pipe = s.add_mesh(fc.Mesh(*shapes.box((rng.uniform(8, 40), 0.08, 0.08))))
    cyl = s.add_mesh(fc.Mesh(*shapes.cylinder(0.05, rng.uniform(5, 20), 12)))
    box = s.add_mesh(fc.Mesh(*shapes.box((0.6, 0.5, 0.7))))
    clearance = float(rng.choice([0.02, 0.1]))
    s.set_rule(0, 0, clearance)
    s.set_rule(0, 1, 2 * clearance)
    s.set_rule(1, 1, 0.0, fc.Policy.ALLOW_CONTACT)
    yaw0, spread = rng.uniform(0.3, 1.2), float(rng.choice([6.0, 15.0]))
    for _ in range(220):
        kind = rng.integers(0, 10)
        p = rng.uniform(-spread, spread, 3) * [1, 1, 0.15] + [big, -big, 0.5 * big]
        if kind < 6:
            s.add_instance(pipe, shapes.xform(p, (0, 0, yaw0 + rng.normal(0, 0.002))), 0,
                           clearance=float(rng.choice([0, 0, 0.05])), tolerance=float(rng.choice([0, 0.003])))
        elif kind < 8:
            s.add_instance(cyl, shapes.xform(p, tuple(rng.uniform(-3, 3, 3))), 0, tolerance=float(rng.choice([0, 0.003])))
        else:
            s.add_instance(box, shapes.xform(p, (0, 0, rng.uniform(-3, 3))), 1, clearance=float(rng.choice([0, 0.2])))
    o = fc.Options(threads=[1, 4, 8][seed % 3])
    n, projected, _ = _compare(s, o, reference=seed < 3)
    assert n > 20 and projected == 2
    # the slab has to be rebuilt after every kind of change to the tree
    ids = rng.choice(s.num_instances, 12, replace=False).astype(np.uint32)
    s.move(ids, np.stack([shapes.xform(rng.uniform(-0.3, 0.3, 3), (0, 0, rng.uniform(-0.2, 0.2))) @ s.transform(int(i)) for i in ids]), o)
    _compare(s, o)
    s.remove_instance(int(ids[0]))
    s.set_rule(0, 0, 0.15)
    s.insert(pipe, shapes.xform(np.array([big, -big, 0.5 * big]), (0, 0, yaw0)), 0, options=o)
    n, projected, _ = _compare(s, o, reference=seed < 2)
    assert n > 20 and projected == 2


@pytest.mark.parametrize("seed", range(6))
def test_reuse_only_between_identical_relative_placements(seed):
    # 400 pairs standing in a grid, half of them exactly at the same relative placement
    # (reuse applies) and the rest off by anything from a millimetre down to one ulp, on
    # both sides of the 0.25 m limit.  A pair one ulp inside the limit and a pair one ulp
    # outside must each get their own answer.
    rng = np.random.default_rng(1000 + seed)
    big = [0.0, 1000.0, 123456.789][seed % 3]
    pitch = float(rng.choice([4.0, 3.3, 7.77]))
    s = fc.Scene()
    cube = s.add_mesh(fc.Mesh(*shapes.box((1.0, 1.0, 1.0))))
    V, T = shapes.box((3.0, 0.1, 0.1))
    diag = s.add_mesh(fc.Mesh(V @ shapes.xform((0, 0, 0), (0.3, 0.4, 0.5))[:3, :3].T, T))  # held in its principal frame
    s.set_rule(0, 0, 0.25)
    for i in range(400):
        base = np.array([big + pitch * (i % 40), -big + pitch * (i // 40), 0.0])
        mesh = cube if i % 3 else diag
        yaw = 0.0 if i % 5 else 0.7
        dx = 1.25 + rng.choice([-1e-3, 0.0, 0.0, 1e-9, 3e-9, -3e-10, 2e-16, -2e-16, 1e-3])
        if i % 7 == 0:
            dx = np.nextafter(1.25, 0.0 if rng.random() < 0.5 else 9.0)
        s.add_instance(mesh, shapes.xform(base, (0, 0, yaw)), 0)
        s.add_instance(mesh, shapes.xform(base + [dx, 0, 0], (0, 0, yaw)), 0)
    o = fc.Options(threads=[1, 8][seed % 2])
    if seed % 4 == 3:
        o.eps_clear = 0.0
    n, _, reused = _compare(s, o, reference=seed < 3)
    assert n > 30 and reused > 0
