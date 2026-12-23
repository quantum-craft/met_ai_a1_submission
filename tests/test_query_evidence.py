"""Independent checks for face ids, early exits, local gap and class-restricted scans."""
import numpy as np
import pytest

import fabclash as fc
from fabclash import shapes
from helpers import random_model


def assert_face(scene, instance, face, point):
    """Check the source triangle in world space, even on a non-exact row."""
    vertices, faces = scene.mesh(scene.mesh_of(instance)).geometry()
    assert 0 <= face < len(faces)
    tri = shapes.apply(scene.transform(instance), vertices[faces[face]])
    basis = (tri[1:] - tri[0]).T
    uv = np.linalg.lstsq(basis, np.asarray(point) - tri[0], rcond=None)[0]
    assert min(uv) >= -1e-10 and sum(uv) <= 1 + 1e-10
    np.testing.assert_allclose(tri[0] + basis @ uv, point, atol=1e-11, rtol=0)


@pytest.mark.parametrize("x, gap", [(1.0000002, 2e-7), (0.9999998, 0.0)])
def test_touch_band_early_exit_preserves_face_evidence(x, gap):
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*shapes.box()))
    s.add_instance(m, np.eye(4))
    s.add_instance(m, shapes.xform((x, 0, 0.9999997)))
    s.set_rule(0, 0, 1e-6)
    s.check_all()
    row, = fc.clash_table(s)
    assert row["status"] == "contact" and not row["exact"]
    assert row["distance"] <= 1e-6
    assert_face(s, 0, row["ta"], row["point_a"])
    assert_face(s, 1, row["tb"], row["point_b"])
    q = s.measure_pair(0, 1)
    assert q["witness_m"] == pytest.approx(gap, abs=1e-12)
    assert q["lower"] <= gap + 1e-12
    assert q["surface_error_m"] < 1e-12
    assert_face(s, 0, q["ta"], q["pa"])
    assert_face(s, 1, q["tb"], q["pb"])


@pytest.mark.parametrize("x, status", [(0.99, "hard"), (1.0, "contact")])
def test_early_exit_witnesses_follow_both_bodies(x, status):
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*shapes.box()))
    s.add_instance(m, np.eye(4))
    s.add_instance(m, shapes.xform((x, 0.1, -0.2)))
    s.check_all()
    initial, = fc.clash_table(s)
    assert initial["status"] == status and not initial["exact"]
    delta = shapes.xform((8.0, 16.0, -1.0), (0.1, 0.4, 0.75))
    targets = np.stack([delta @ s.transform(i) for i in (0, 1)])
    s.move(np.array([0, 1], dtype=np.uint32), targets, rigid_group=True)
    moved, = fc.clash_table(s)
    assert moved["status"] == status and not moved["exact"]
    for i, key in enumerate(("a", "b")):
        fid = moved["t" + key]
        assert fid == initial["t" + key]
        point = moved["point_" + key]
        expect = delta @ np.r_[initial["point_" + key], 1.0]
        np.testing.assert_allclose(point, expect[:3], rtol=0, atol=1e-12)
        assert_face(s, i, fid, point)


def test_reframed_asset_keeps_original_triangle_order():
    # Two parallel diagonal bars. Export copies must not let a caller mutate a scene.
    raw_v, raw_t = shapes.moved(shapes.box((8, 0.4, 0.2)), shapes.xform(rpy=(0, 0, np.pi / 4)))
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(raw_v, raw_t))
    assert s.in_principal_frame(m)
    v, t = s.mesh(m).geometry()
    np.testing.assert_array_equal(v[t], raw_v[raw_t])
    v[:] = 0
    t[:] = 0
    v, t = s.mesh(m).geometry()
    np.testing.assert_array_equal(v[t], raw_v[raw_t])
    s.add_instance(m, np.eye(4))
    s.add_instance(m, shapes.xform((0, 0, 0.22)))
    s.set_rule(0, 0, 0.03)
    s.check_all()
    row, = fc.clash_table(s)
    assert row["status"] == "clearance"
    assert_face(s, 0, row["ta"], row["point_a"])
    assert_face(s, 1, row["tb"], row["point_b"])
    q = s.measure_pair(1, 0)
    assert q["witness_m"] == pytest.approx(0.02, abs=1e-12)
    assert_face(s, 1, q["ta"], q["pa"])
    assert_face(s, 0, q["tb"], q["pb"])


def test_preserve_local_witness_distance_at_large_translation():
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*shapes.box((1.975, 1, 1))))
    for x in (1e8, 1e8 + 2):
        s.add_instance(m, shapes.xform((x, 0, 0)))
    q = s.measure_pair(0, 1)
    assert q["witness_m"] == pytest.approx(0.025, abs=1e-12)
    assert q["world_scale_m"] > 1e8 and q["scale_m"] < 10
    # Display coordinates have lost some bits. Do not silently substitute this value.
    assert abs(np.linalg.norm(q["pa"] - q["pb"]) - q["witness_m"]) > 1e-10


def test_budget_exhaustion_does_not_invent_faces():
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*shapes.box(subdiv=2)))
    s.add_instance(m, np.eye(4))
    s.add_instance(m, shapes.xform((0.9, 0, 0)))
    q = s.measure_pair(0, 1, max_visits=1)
    assert q["incomplete"] and not q["exact"]
    assert q["ta"] == q["tb"] == -1 and np.isinf(q["witness_m"])
    opt = fc.Options()
    opt.max_visits = 1
    s.check_all(opt)
    row, = fc.clash_table(s)
    assert row["status"] == "unknown" and not row["exact"]
    assert row["ta"] is None and row["tb"] is None
    with pytest.raises(ValueError):
        s.measure_pair(0, 0)
    s.remove_instance(1)
    with pytest.raises(ValueError):
        s.measure_pair(0, 1)


def test_role_queries_are_unordered_and_leave_global_results_intact():
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*shapes.box()))
    for i, kind in enumerate((0, 1, 1, 2)):
        s.add_instance(m, shapes.xform((0.2 * i, 0, 0)), kind)
    s.set_pair_policy(1, 3, fc.Policy.IGNORE)
    s.check_all()
    full = fc.clash_table(s)
    assert len(full) == 5
    for left, right, expected in [
        ([1], [0], {(0, 1), (0, 2)}),   # smaller ids on the unvisited side
        ([0], [1], {(0, 1), (0, 2)}),
        ([1, 1], [1], {(1, 2)}),         # intersecting class sets, no self-pairs
        ([1, 0], [2, 1], {(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)}),
        ([0], [0], set()),
        ([], [1], set()),
        ([1], [], set()),
        ([0, 1, 1, 2], [0, 0, 1, 2], {(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)}),
    ]:
        a, b, _ = s.role_candidates(left, right)
        assert set(zip(a, b)) == expected and len(a) == len(expected)
        stats, hits = s.check_roles(left, right)
        assert stats["candidates"] == stats["evaluated"] == len(expected)
        assert fc.clash_table(s, clashes=hits) == [r for r in full if (r["a"], r["b"]) in expected]
        assert fc.clash_table(s) == full
    with pytest.raises(ValueError):
        s.check_roles([1], [64])
    with pytest.raises(ValueError):
        s.role_candidates([64], [0])
    s.remove_instance(0)
    assert s.check_roles([1], [0])[0]["candidates"] == 0
    assert s.num_clashes == 2


def test_role_queries_match_filtering_the_full_scan_afterwards():
    rng = np.random.default_rng(144)

    def records(c):
        return sorted(zip(c["a"], c["b"], c["required"], c["status"], c["ta"], c["tb"]))

    for case in range(8):
        scene = random_model(rng, n=60, spread=2.5).build().fork(protect_margins=True)
        opt = fc.Options(threads=2)
        opt.use_obb = case % 2 == 1
        opt.use_projection = case % 4 != 0
        scene.check_all(opt)
        full = records(scene.clashes())
        candidates = sorted(zip(*scene.candidates(opt)))
        for _ in range(8):
            left = [i for i in range(4) if rng.random() < 0.65]
            right = [i for i in range(4) if rng.random() < 0.5]

            def selected(a, b, *_):
                ca, cb = scene.class_of(a), scene.class_of(b)
                return (ca in left and cb in right) or (ca in right and cb in left)

            broad = sorted(zip(*scene.role_candidates(left, right, opt)))
            stats, hits = scene.check_roles(left, right, opt)
            assert broad == [pair for pair in candidates if selected(*pair)]
            assert stats["candidates"] == len(broad)
            assert records(hits) == [pair for pair in full if selected(*pair)]
            assert records(scene.clashes()) == full


def test_explicit_override_can_revert_to_inherited_margin():
    s = fc.Scene().fork(protect_margins=True)
    m = s.add_mesh(fc.Mesh(*shapes.box()))
    s.add_instance(m, np.eye(4), 1)
    s.add_instance(m, shapes.xform((1.01, 0, 0)), 2, 0.025)
    s.set_rule(1, 2, 0.0, fc.Policy.ALLOW_CONTACT, True)
    assert s.class_rule(2, 1) == (0.0, fc.Policy.ALLOW_CONTACT, True)
    assert s.pair_policy(1, 0) is None
    assert s.rule_for(0, 1) == (0.025, fc.Policy.CHECK)
    s.set_pair_policy(1, 0, fc.Policy.ALLOW_CONTACT)
    assert s.pair_policy(0, 1) == fc.Policy.ALLOW_CONTACT
    assert s.rule_for(0, 1) == (0.0, fc.Policy.ALLOW_CONTACT)
    s.clear_pair_policy(0, 1)
    assert s.pair_policy(0, 1) is None
    assert s.rule_for(0, 1) == (0.025, fc.Policy.CHECK)
    s.remove_instance(1)
    with pytest.raises(ValueError):
        s.pair_policy(0, 1)
