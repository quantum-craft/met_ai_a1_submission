"""Input-side features: geometric tolerance per object, the oriented-box broad phase,
and the asset report (Mesh.diagnose)."""
import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes
from helpers import CHECK, S_CLEARANCE

OPT = fc.Options()


def clash_set(cl):
    return {(int(a), int(b)) for a, b in zip(cl["a"], cl["b"])}


def T(x=0.0, y=0.0, z=0.0):
    return shapes.xform((x, y, z))


# ---------------------------------------------------------------- tolerance


def test_tolerance_adds_to_the_required_distance():
    box = fc.Mesh(*shapes.box((1, 1, 1)))
    for tol_a, tol_b, expect in ((0.0, 0.0, False), (0.02, 0.02, False), (0.03, 0.03, True), (0.0, 0.06, True)):
        s = fc.Scene()
        m = s.add_mesh(box)
        s.set_rule(0, 0, 0.05, CHECK)
        s.add_instance(m, T(), 0, tolerance=tol_a)
        s.add_instance(m, T(1.1), 0, tolerance=tol_b)  # faces 0.1 m apart
        s.check_all(OPT)
        ref = s.check_all_reference(OPT)
        assert (s.num_clashes == 1) == expect and len(ref["a"]) == s.num_clashes
        assert s.rule_for(0, 1)[0] == pytest.approx(0.05 + tol_a + tol_b)
        if expect:
            c = s.clashes()
            assert c["status"][0] == S_CLEARANCE and c["required"][0] == pytest.approx(0.05 + tol_a + tol_b)
        assert s.tolerance(1) == tol_b
    s = fc.Scene()
    m = s.add_mesh(box)
    with pytest.raises(ValueError):
        s.add_instance(m, T(), 0, tolerance=-1e-3)
    # the editing path sees it too
    s.add_instance(m, T(), 0)
    s.check_all(OPT)
    s.insert(m, T(1.004), 0, tolerance=0.005)
    assert s.num_clashes == 1 and s.clashes()["required"][0] == pytest.approx(0.005)


def test_tolerance_reaches_through_the_broad_phase():
    """A large tolerance must widen the search, not only the verdict."""
    rng = np.random.default_rng(3)
    box = fc.Mesh(*shapes.box((0.5, 0.5, 0.5)))
    s = fc.Scene()
    m = s.add_mesh(box)
    s.set_rule(0, 0, 0.1, CHECK)
    tol = rng.uniform(0, 0.8, 60)
    for k in range(60):
        s.add_instance(m, T(*rng.uniform(-4, 4, 3)), 0, tolerance=float(tol[k]))
    s.check_all(OPT)
    assert clash_set(s.clashes()) == clash_set(s.check_all_reference(OPT))
    assert s.num_clashes > 20


# ---------------------------------------------------------------- oriented boxes


def test_diagonal_assets_get_a_principal_axis_box():
    pipe = fc.Mesh(*shapes.cylinder_between((0, 0, 0), (8, 6, 0), 0.05, seg=12))
    assert pipe.obb_tight
    assert np.allclose(sorted(pipe.obb_half), [0.05, 0.05, 5.0], atol=0.01)
    long_axis = pipe.obb_axes[int(np.argmax(pipe.obb_half))]
    assert abs(abs(long_axis @ np.array([0.8, 0.6, 0.0])) - 1.0) < 1e-9
    assert not fc.Mesh(*shapes.box((1, 2, 3))).obb_tight


@pytest.mark.parametrize("baked", [True, False])
def test_oriented_boxes_remove_what_world_boxes_cannot(baked):
    """Parallel diagonal pipes 0.5 m apart: every world box overlaps dozens of others."""
    if baked:  # the direction is in the asset, the placements are translations
        mesh = fc.Mesh(*shapes.cylinder_between((0, 0, 0), (8, 6, 0), 0.05, seg=12))
        R = np.eye(4)
    else:  # an axis-aligned asset, rotated when placed
        mesh = fc.Mesh(*shapes.cylinder_between((0, 0, 0), (10, 0, 0), 0.05, seg=12))
        R = shapes.rot_z(np.arctan2(6, 8))
    side = np.array([-0.6, 0.8, 0.0])
    s = fc.Scene()
    m = s.add_mesh(mesh)
    s.set_rule(0, 0, 0.06, CHECK)
    n = 60
    for k in range(n):
        X = R.copy()
        off = 0.5 * k - (0.42 if k in (7, 31) else 0.0)  # two of them pushed to 80 mm (20 mm of air) from a neighbour
        X[:3, 3] = side * off + np.array([0, 0, 0.3 * (k % 3 == 0) * 0])
        s.add_instance(m, X, 0)
    on, off_ = fc.Options(), fc.Options()
    off_.use_obb = False
    a, _, _ = s.candidates(on)
    b, _, _ = s.candidates(off_)
    assert len(a) == 2 and len(b) > 10 * len(a)
    s.check_all(on)
    found = clash_set(s.clashes())
    s.check_all(off_)
    assert found == clash_set(s.clashes()) == clash_set(s.check_all_reference(on))
    assert len(found) == 2


def test_oriented_boxes_keep_random_scenes_identical():
    rng = np.random.default_rng(11)
    lib = [
        fc.Mesh(*shapes.cylinder_between((0, 0, 0), rng.uniform(1, 3, 3), 0.06, seg=8)),
        fc.Mesh(*shapes.box((2.5, 0.1, 0.1))),
        fc.Mesh(*shapes.box((0.6, 0.5, 0.4))),
    ]
    s = fc.Scene()
    for mesh in lib:
        s.add_mesh(mesh)
    s.set_rule(0, 0, 0.1, CHECK)
    for _ in range(120):
        X = shapes.random_rotation(rng)
        X[:3, 3] = rng.uniform(-3, 3, 3)
        s.add_instance(int(rng.integers(3)), X, 0)
    on, off_ = fc.Options(), fc.Options()
    off_.use_obb = False
    ca = s.candidates(on)[0]
    cb = s.candidates(off_)[0]
    assert len(ca) < len(cb)
    s.check_all(on)
    found = clash_set(s.clashes())
    assert found == clash_set(s.check_all_reference(on)) and len(found) > 30
    # and on the editing path
    ids = np.arange(10, dtype=np.uint32)
    for _ in range(20):
        X = np.stack([shapes.random_rotation(rng) for _ in ids])
        X[:, :3, 3] = rng.uniform(-3, 3, (len(ids), 3))
        s.move(ids, X, on)
    inc = clash_set(s.clashes())
    s.check_all(off_)
    assert inc == clash_set(s.clashes())


# ---------------------------------------------------------------- asset report


def test_report_of_clean_and_broken_assets():
    V, Tr = shapes.box((1, 2, 3))
    r = fc.Mesh(V, Tr).diagnose()
    assert r["closed"] and not r["inward"] and r["volume"] == pytest.approx(6.0) and r["area"] == pytest.approx(22.0)
    assert (r["degenerate"], r["open_edges"], r["nonmanifold_edges"], r["misoriented_edges"]) == (0, 0, 0, 0)
    assert r["self_checked"] and r["self_crossings"] == 0 and r["self_contacts"] == 0 and r["components"] == 1

    r = fc.Mesh(V, Tr[:, ::-1].copy()).diagnose()  # inside out
    assert r["closed"] and r["inward"] and r["volume"] == pytest.approx(-6.0)

    r = fc.Mesh(V, Tr[1:].copy()).diagnose()  # one triangle missing
    assert not r["closed"] and r["open_edges"] == 3

    flipped = Tr.copy()
    flipped[0] = flipped[0, ::-1]
    r = fc.Mesh(V, flipped).diagnose()  # one triangle the wrong way round
    assert not r["closed"] and r["misoriented_edges"] == 3 and r["open_edges"] == 0

    V2 = np.vstack([V, [[9.0, 9.0, 9.0]]])
    sliver = np.vstack([Tr, [[0, 1, 1]], [[0, len(V), len(V)]]]).astype(np.uint32)
    r = fc.Mesh(V2, sliver).diagnose()
    assert r["degenerate"] == 2


def test_report_finds_parts_that_pass_through_each_other():
    a = shapes.box((1, 1, 1))
    r = fc.Mesh(*shapes.merge([a, shapes.box((1, 1, 1), center=(0.5, 0.3, 0.2))])).diagnose()
    assert r["closed"] and r["self_crossings"] > 0 and r["first_crossing"][0] >= 0 and r["components"] == 2
    r = fc.Mesh(*shapes.merge([a, shapes.box((1, 1, 1), center=(0.3, 0.2, 1.0))])).diagnose()  # stacked: touching only
    assert r["self_crossings"] == 0 and r["self_contacts"] > 0
    r = fc.Mesh(*shapes.merge([a, shapes.box((1, 1, 1), center=(3.0, 0.0, 0.0))])).diagnose()
    assert r["self_crossings"] == 0 and r["self_contacts"] == 0
    r = fc.Mesh(*shapes.torus(1.0, 0.3, nu=24, nv=12)).diagnose()
    assert r["closed"] and r["self_crossings"] == 0 and r["self_contacts"] == 0 and not r["inward"]
    r = fc.Mesh(*a).diagnose(self_test=False)
    assert not r["self_checked"]


def test_every_asset_of_the_plant_is_what_the_engine_assumes():
    m = fab.make_fab(**fab.SIZES["S"])
    bad, crossing = [], 0
    for name, mesh in zip(m.mesh_names, m.meshes):
        r = mesh.diagnose()
        ok = r["closed"] and not r["inward"] and r["self_checked"] and r["volume"] > 0
        if not ok or r["degenerate"] or r["open_edges"] or r["misoriented_edges"]:
            bad.append((name, r))
        crossing += r["self_crossings"] > 0
    assert not bad, bad
    # Many assets are unions of overlapping solids, as equipment models usually are.  That
    # is reported, not refused: inside/outside is decided by the winding number.
    assert crossing > len(m.meshes) // 4


# ---------------------------------------------------------------- principal-frame assets


def test_principal_frame_assets_give_the_same_answers():
    """Diagonal assets are held in their principal frame.  Nothing a caller can observe
    may change: verdicts, distances, triangle indices, transforms."""
    rng = np.random.default_rng(5)
    lib = [
        shapes.cylinder_between((0, 0, 0), (3, 2, 1), 0.05, seg=8),
        shapes.cylinder_between((0, 0, 0), (1, -2, 2), 0.08, seg=6),
        shapes.box((0.5, 0.4, 0.3)),
    ]
    meshes = [fc.Mesh(V, T_) for V, T_ in lib]
    n = 90
    X = np.stack([shapes.random_rotation(rng) for _ in range(n)])
    X[:, :3, 3] = rng.uniform(-2.5, 2.5, (n, 3))
    which = rng.integers(3, size=n)
    scenes = []
    for principal in (True, False):
        s = fc.Scene()
        for mesh in meshes:
            s.add_mesh(mesh, principal_frame=principal)
        s.set_rule(0, 0, 0.1, CHECK)
        for k in range(n):
            s.add_instance(int(which[k]), X[k], 0)
        scenes.append(s)
    sa, sb = scenes
    assert sa.in_principal_frame(0) and sa.in_principal_frame(1) and not sa.in_principal_frame(2)
    assert not sb.in_principal_frame(0)
    assert sa.mesh(0) is meshes[0]
    assert all(np.array_equal(sa.transform(k), sb.transform(k)) and np.allclose(sa.transform(k), X[k], atol=1e-12) for k in range(n))

    def same(what):
        ca, cb = sa.clashes(), sb.clashes()
        assert list(zip(ca["a"], ca["b"], ca["status"])) == list(zip(cb["a"], cb["b"], cb["status"])), what
        assert np.allclose(ca["distance"], cb["distance"], atol=1e-9, rtol=0), what
        return ca

    sa.check_all(OPT)
    sb.check_all(OPT)
    c = same("static")
    assert len(c["a"]) > 30
    # against the plain distance query on the meshes and transforms as supplied
    for a, b, d, st, ta, tb in list(zip(c["a"], c["b"], c["distance"], c["status"], c["ta"], c["tb"]))[:40]:
        r = fc.pair_distance(meshes[which[a]], X[a], meshes[which[b]], X[b])
        if st == S_CLEARANCE:
            assert abs(r["dist"] - d) < 1e-9
            tri_a = lib[which[a]][0][lib[which[a]][1][ta]] @ X[a][:3, :3].T + X[a][:3, 3]
            tri_b = lib[which[b]][0][lib[which[b]][1][tb]] @ X[b][:3, :3].T + X[b][:3, 3]
            assert abs(np.sqrt(fc.tri_tri_dist2(tri_a[None], tri_b[None])[0][0]) - d) < 1e-9  # the indices are the caller's
        else:
            assert r["dist"] <= OPT.eps_touch or st == 4
    ids = np.arange(12, dtype=np.uint32)
    for _ in range(15):
        Y = np.stack([shapes.random_rotation(rng) for _ in ids])
        Y[:, :3, 3] = rng.uniform(-2.5, 2.5, (len(ids), 3))
        sa.move(ids, Y, OPT)
        sb.move(ids, Y, OPT)
        same("move")
        assert np.array_equal(sa.transform(3), sb.transform(3)) and np.allclose(sa.transform(3), Y[3], atol=1e-12)
    goal = shapes.random_rotation(rng)
    goal[:3, 3] = (2.0, -1.0, 0.5)
    ra = sa.sweep(ids[:1], goal[None], OPT, first_only=False)
    rb = sb.sweep(ids[:1], goal[None], OPT, first_only=False)
    assert list(zip(ra["hits"]["a"], ra["hits"]["b"])) == list(zip(rb["hits"]["a"], rb["hits"]["b"]))
    # both parameters lie in the band where the pair is within tol of its limit
    assert np.allclose(ra["hits"]["t"], rb["hits"]["t"], atol=1e-5, rtol=0)
