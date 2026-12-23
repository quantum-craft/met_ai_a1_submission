"""Scene-level behaviour: the BVH/TLAS pipeline against an all-pairs brute-force
reference, rule semantics, and the central invariant of the editing path:
after any sequence of moves the incrementally maintained violation set equals the one
computed from scratch."""
import numpy as np
import pytest

import fabclash as fc
from fabclash import shapes
from helpers import (
    ALLOW,
    CHECK,
    IGNORE,
    S_CLEARANCE,
    S_CONTACT,
    S_CONTAINED,
    S_HARD,
    S_UNKNOWN,
    Model,
    assert_same_clashes,
    clash_map,
    random_model,
)

I4 = np.eye(4)


def _unit_box_model(rules):
    return Model([fc.Mesh(*shapes.box((1, 1, 1))), fc.Mesh(*shapes.box((1, 1, 1), subdiv=3)), fc.Mesh(*shapes.sphere(0.25, nu=12, nv=6))], rules)


# ----------------------------------------------------------------------------- static path
@pytest.mark.parametrize("seed,threads", [(1, 1), (2, 0), (3, 0), (4, 4)])
def test_check_all_matches_brute_force_reference(seed, threads):
    rng = np.random.default_rng(seed)
    model = random_model(rng, n=70, spread=2.8)
    scene = model.build()
    opt = fc.Options(threads=threads)
    stats = scene.check_all(opt)
    got = clash_map(scene.clashes())
    ref = clash_map(scene.check_all_reference(opt))
    assert_same_clashes(got, ref, what=f"seed {seed}")
    kinds = {s: sum(1 for v in got.values() if v[0] == s) for s in (S_CLEARANCE, S_CONTACT, S_HARD, S_CONTAINED)}
    print(f"\n[static vs reference] seed={seed} objects=70 candidates={stats['candidates']} violations={len(got)} by status={kinds}")
    assert kinds[S_HARD] > 10 and kinds[S_CLEARANCE] > 3  # the scene really exercises the cases
    assert scene.tree_valid()


def test_any_hit_mode_finds_the_same_violations():
    rng = np.random.default_rng(21)
    model = random_model(rng, n=80, spread=3.0)
    exact_scene, fast_scene = model.build(), model.build()
    exact_scene.check_all(fc.Options())
    fast_scene.check_all(fc.Options(any_hit=True))
    exact, fast = clash_map(exact_scene.clashes()), clash_map(fast_scene.clashes())
    assert set(exact) == set(fast)
    for k, (s, d, e, r) in fast.items():
        assert s == exact[k][0], k
        assert d >= exact[k][1] - 1e-9  # an upper bound on the distance ...
        if s == S_CLEARANCE:
            assert d < r  # ... that still proves the violation


def test_threshold_semantics_at_the_limit():
    """Objects placed exactly at the required clearance pass; a micrometre closer fails.
    Exactly touching is contact.  These are the placements an editor with snapping produces."""
    rules = [(0, 0, 0.6, CHECK, False), (0, 1, 0.0, ALLOW, False), (1, 1, 0.0, CHECK, False)]

    def verdict(gap, cls_a=0, cls_b=0, world=(0.0, 0.0, 0.0)):
        m = _unit_box_model(rules)
        w = np.array(world)
        m.add(0, shapes.xform(w), cls_a)
        m.add(1, shapes.xform(w + [1.0 + gap, 0.1, -0.2]), cls_b)
        s = m.build()
        s.check_all()
        cl = clash_map(s.clashes())
        return cl[(0, 1)][0] if cl else 0

    for world in [(0, 0, 0), (512.0, -384.0, 64.0), (123.456, 789.012, 45.678)]:
        assert verdict(0.6, world=world) == 0, world  # exactly at the limit
        assert verdict(0.6 + 1e-6, world=world) == 0
        assert verdict(0.6 - 1e-6, world=world) == S_CLEARANCE
        assert verdict(0.3, world=world) == S_CLEARANCE
        assert verdict(0.0, world=world) == S_CONTACT  # touching where a clearance is required
        assert verdict(-0.01, world=world) == S_HARD
        # contact allowed: resting is fine, penetration is not
        assert verdict(0.0, 0, 1, world) == 0
        assert verdict(-0.0002, 0, 1, world) == 0  # within eps_depth
        assert verdict(-0.01, 0, 1, world) == S_HARD
        # no clearance required, contact not allowed
        assert verdict(1e-4, 1, 1, world) == 0
        assert verdict(0.0, 1, 1, world) == S_CONTACT


def test_zones_groups_and_pair_overrides():
    rules = [(0, 0, 0.5, CHECK, True), (1, 1, 0.5, CHECK, False), (0, 1, 0.0, CHECK, False)]

    def run(cls, zone_a, zone_b, group_a=0, group_b=0, gap=0.3, override=None):
        m = _unit_box_model(rules)
        m.add(0, I4, cls, group=group_a, zone=zone_a)
        m.add(0, shapes.xform((1.0 + gap, 0, 0)), cls, group=group_b, zone=zone_b)
        s = m.build()
        if override is not None:
            s.set_pair_policy(0, 1, override)
        s.check_all()
        cl = clash_map(s.clashes())
        return cl[(0, 1)][0] if cl else 0

    # access clearance (same_zone_only): waived across zones, kept within a zone and for zone 0
    assert run(0, 1, 1) == S_CLEARANCE
    assert run(0, 1, 2) == 0
    assert run(0, 0, 2) == S_CLEARANCE
    assert run(0, 1, 2, gap=-0.05) == S_HARD  # ... but a collision across zones is still a collision
    # field clearance: straight-line distance regardless of zones
    assert run(1, 1, 2) == S_CLEARANCE
    # parts of one assembly are never checked against each other
    assert run(1, 1, 1, group_a=5, group_b=5, gap=-0.2) == 0
    assert run(1, 1, 1, group_a=5, group_b=6, gap=-0.2) == S_HARD
    # per-pair overrides
    assert run(1, 1, 1, gap=-0.2, override=IGNORE) == 0
    assert run(1, 1, 1, gap=0.0, override=ALLOW) == 0
    assert run(1, 1, 1, gap=-0.2, override=ALLOW) == S_HARD


def test_pair_override_to_check_reaches_as_far_as_the_rule_says():
    """A per-pair override can turn an ignored or contact-allowed class pair into a checked
    one; the clearance written in that class rule then applies.  No *checked* rule of
    either class reaches that far, so the broad phase has to know about it on its own."""
    opt = fc.Options()
    for policy in (IGNORE, ALLOW):
        rules = [(0, 0, 0.0, CHECK, False), (0, 1, 5.0, policy, False), (1, 1, 0.0, CHECK, False)]
        m = _unit_box_model(rules)
        m.add(0, I4, 0)
        m.add(0, shapes.xform((4.0, 0, 0)), 1)  # faces 3 m apart
        s = m.build()
        s.check_all(opt)
        assert s.num_clashes == 0
        s.set_pair_policy(0, 1, CHECK)
        s.check_all(opt)
        got = clash_map(s.clashes())
        assert_same_clashes(got, clash_map(s.check_all_reference(opt)), what=f"override of {policy}")
        assert got[(0, 1)][0] == S_CLEARANCE and abs(got[(0, 1)][1] - 3.0) < 1e-12 and got[(0, 1)][3] == 5.0
        # ... and on the editing path: out of reach, back in, and a newly inserted object
        s.move(np.array([1], dtype=np.uint32), shapes.xform((6.5, 0, 0))[None], opt)  # 5.5 m apart
        assert s.num_clashes == 0
        s.move(np.array([1], dtype=np.uint32), shapes.xform((5.5, 0, 0))[None], opt)  # 4.5 m apart
        assert clash_map(s.clashes())[(0, 1)][0] == S_CLEARANCE
        new = s.insert(0, shapes.xform((0, 3.0, 0)), cls=1, options=opt)  # 2 m from object 0: rule still IGNORE / ALLOW
        assert (0, new) not in clash_map(s.clashes())
        s.set_pair_policy(0, new, CHECK)
        s.move(np.array([new], dtype=np.uint32), shapes.xform((0, 3.0, 0))[None], opt)  # re-examine it in place
        assert clash_map(s.clashes())[(0, new)][0] == S_CLEARANCE
        assert_same_clashes(clash_map(s.clashes()), clash_map(s.check_all_reference(opt)), what="after editing")


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_random_rules_and_pair_overrides_match_reference(seed):
    """Random rule tables in which ignored and contact-allowed class pairs carry a
    clearance too, and random per-pair overrides in all three directions."""
    rng = np.random.default_rng(seed)
    rules = [(a, b, float(rng.choice([0.0, 0.05, 0.4, 1.2])), [CHECK, IGNORE, ALLOW][int(rng.integers(3))], bool(rng.random() < 0.3))
             for a in range(4) for b in range(a, 4)]
    model = random_model(rng, n=60, spread=3.5)
    model.rules = rules
    scene = model.build()
    n = len(model.items)
    overrides = 0
    for _ in range(400):
        a, b = (int(x) for x in rng.choice(n, size=2, replace=False))
        scene.set_pair_policy(a, b, [CHECK, IGNORE, ALLOW][int(rng.integers(3))])
        overrides += 1
    opt = fc.Options()
    scene.check_all(opt)
    got = clash_map(scene.clashes())
    assert_same_clashes(got, clash_map(scene.check_all_reference(opt)), what=f"seed {seed}")
    # the editing path under the same rules
    for step in range(60):
        ids = rng.choice(n, size=1 if rng.random() < 0.7 else 3, replace=False)
        X = _random_move(rng, model, ids, 3.5)
        scene.move(ids.astype(np.uint32), X, opt)
        for i, x in zip(ids, X):
            model.items[int(i)][1] = x
        if step % 12 == 11:
            assert_same_clashes(clash_map(scene.clashes()), clash_map(scene.check_all_reference(opt)), what=f"seed {seed} step {step}")
    assert_same_clashes(clash_map(scene.clashes()), clash_map(scene.check_all_reference(opt)), what=f"seed {seed} final")
    print(f"\n[rules + overrides] seed={seed} overrides={overrides} violations: static {len(got)}, after editing {scene.num_clashes}")
    assert len(got) > 20


def test_per_instance_clearance_and_containment():
    rules = [(0, 0, 0.0, CHECK, False)]
    m = _unit_box_model(rules)
    m.add(0, I4, 0, clearance=0.0)
    m.add(0, shapes.xform((1.4, 0, 0)), 0, clearance=0.5)  # this instrument demands 0.5 m around itself
    m.add(0, shapes.xform((0, 3.0, 0)), 0)
    m.add(2, shapes.xform((0.1, 3.0, 0.1)), 0)  # a small sphere entirely inside box 2: no surface contact at all
    s = m.build()
    s.check_all()
    cl = clash_map(s.clashes())
    assert cl[(0, 1)][0] == S_CLEARANCE and abs(cl[(0, 1)][1] - 0.4) < 1e-12 and cl[(0, 1)][3] == 0.5
    assert cl[(2, 3)][0] == S_CONTAINED and cl[(2, 3)][1] > 0.1
    assert set(cl) == {(0, 1), (2, 3)}


def test_budget_exhaustion_is_reported_not_swallowed():
    """If the work budget runs out there is no proof either way, and the pair must show
    up as a violation of kind UNKNOWN instead of silently passing."""
    torus = fc.Mesh(*shapes.torus(1.0, 0.3, nu=64, nv=32))
    m = Model([torus], [(0, 0, 0.05, CHECK, False)])
    X = shapes.xform((0.0, 0.0, 1.2), (0.4, 0.2, 0.0))  # close but clear: proving it needs a real traversal
    d = fc.pair_distance(torus, I4, torus, X)["dist"]
    assert 0.05 < d < 0.4, d
    m.add(0, I4, 0)
    m.add(0, X, 0)
    s = m.build()
    s.check_all(fc.Options())
    assert s.num_clashes == 0
    s.check_all(fc.Options(max_visits=20))
    cl = clash_map(s.clashes())
    assert cl[(0, 1)][0] == S_UNKNOWN


def test_budget_exhaustion_keeps_a_proven_violation():
    """Measuring how far apart two close surfaces are can cost far more than proving that
    they are too close.  When the budget runs out during the measurement, the verdict
    must survive: a clearance violation, flagged as not exact, never 'unknown'."""
    torus = fc.Mesh(*shapes.torus(1.0, 0.3, nu=96, nv=48))
    X = shapes.xform((0.0, 0.0, 1.2), (0.4, 0.2, 0.0))
    d = fc.pair_distance(torus, I4, torus, X)["dist"]
    req = 0.5
    assert 0.05 < d < req
    measure = fc.pair_distance(torus, I4, torus, X, dmax=req, stop=1e-6, certify=True, tie=1e-9)["visits"]
    yes_no = fc.pair_distance(torus, I4, torus, X, dmax=req, stop=req, certify=True)["visits"]
    touch = fc.pair_distance(torus, I4, torus, X, dmax=1e-6, stop=1e-6, certify=True)["visits"]
    budget = max(yes_no, touch) + 8
    assert budget < measure // 2, (budget, measure)
    m = Model([torus], [(0, 0, req, CHECK, False)])
    m.add(0, I4, 0)
    m.add(0, X, 0)
    s = m.build()
    s.check_all(fc.Options())
    st, dist, exact, _ = clash_map(s.clashes())[(0, 1)]
    assert st == S_CLEARANCE and exact and abs(dist - d) < 1e-9
    s.check_all(fc.Options(max_visits=budget))
    st, dist, exact, _ = clash_map(s.clashes())[(0, 1)]
    assert st == S_CLEARANCE and not exact
    assert d - 1e-9 <= dist <= req
    print(f"measuring needs {measure} node visits, the yes/no proof {yes_no}; with a budget of {budget} the pair is still "
          f"reported (distance at most {dist:.4f} m, true {d:.4f} m)")


def test_witness_points_lie_on_the_surfaces():
    rng = np.random.default_rng(33)
    model = random_model(rng, n=60, spread=2.6)
    scene = model.build()
    scene.check_all()
    cl = scene.clashes()
    # The early-stop flag does not invalidate the returned face witnesses.
    assert np.count_nonzero(cl["exact"]) > 20
    assert np.any((~cl["exact"]) & (cl["status"] == S_HARD))
    for a, b, d, pa, pb in zip(cl["a"], cl["b"], cl["distance"], cl["pa"], cl["pb"]):
        assert abs(np.linalg.norm(pa - pb) - d) < 1e-9
        for inst, p in ((a, pa), (b, pb)):
            X = scene.transform(int(inst))
            local = (p - X[:3, 3]) @ X[:3, :3]
            mesh = scene.mesh(scene.mesh_of(int(inst)))
            assert mesh.point_distance(local[None, :])[0] < 1e-9


# ----------------------------------------------------------------------------- editing path
def _random_move(rng, model, ids, spread):
    out = []
    for i in ids:
        X = model.items[i][1].copy()
        kind = rng.random()
        if kind < 0.45:  # small nudge (a drag step)
            X[:3, 3] += rng.normal(0, 0.02, 3)
        elif kind < 0.75:  # nudge with rotation
            X = shapes.xform(rpy=rng.normal(0, 0.05, 3)) @ X
            X[:3, 3] = model.items[i][1][:3, 3] + rng.normal(0, 0.05, 3)
        elif kind < 0.9:  # teleport
            X = shapes.random_rotation(rng)
            X[:3, 3] = rng.uniform(-spread, spread, 3) + np.array([200.0, -150.0, 30.0])
        # else: stays where it is (a no-op move must also be handled)
        out.append(X)
    return np.array(out)


@pytest.mark.parametrize(
    "seed,opts",
    [
        (5, dict()),
        (6, dict(use_cache=False)),
        (7, dict(any_hit=True)),
        (8, dict(cache_margin=0.5)),
        (9, dict(parallel_min=1)),
    ],
)
def test_incremental_equals_from_scratch(seed, opts):
    rng = np.random.default_rng(seed)
    spread = 3.0
    model = random_model(rng, n=60, spread=spread)
    scene = model.build()
    opt = fc.Options(**opts)
    scene.check_all(opt)
    skipped = evaluated = 0
    for step in range(260):
        k = 1 if rng.random() < 0.7 else int(rng.integers(2, 6))
        ids = rng.choice(len(model.items), size=k, replace=False)
        X = _random_move(rng, model, ids, spread)
        st = scene.move(ids.astype(np.uint32), X, opt)
        skipped += st["skipped"]
        evaluated += st["evaluated"]
        for i, x in zip(ids, X):
            model.items[i][1] = x
        if step % 13 == 12 or step < 5:
            fresh = model.build()
            fresh.check_all(opt)
            assert_same_clashes(clash_map(scene.clashes()), clash_map(fresh.clashes()), what=f"seed {seed} step {step}")
            assert scene.tree_valid()
    fresh = model.build()
    fresh.check_all(opt)
    assert_same_clashes(clash_map(scene.clashes()), clash_map(fresh.clashes()), what=f"seed {seed} final")
    print(f"\n[incremental == scratch] seed={seed} opts={opts} pair evaluations={evaluated} skipped by motion bound={skipped}")
    if opts.get("use_cache", True):
        assert skipped > 0
    else:
        assert skipped == 0


def test_long_drag_with_cache_matches_scratch_every_step():
    """One object dragged along a path through a crowd, checked against a from-scratch
    computation at every single step (this is where a stale cache entry would show)."""
    rng = np.random.default_rng(41)
    model = random_model(rng, n=45, spread=2.5)
    scene = model.build()
    opt = fc.Options()
    scene.check_all(opt)
    mover = 7
    X = model.items[mover][1].copy()
    base = X[:3, 3].copy()
    for step in range(150):
        t = step / 150.0
        X = shapes.xform(rpy=(0.3 * t, 0.0, 2.0 * t)) @ model.items[mover][1]
        X[:3, 3] = base + np.array([4.0 * t - 2.0, 1.5 * np.sin(6 * t), 0.5 * np.cos(4 * t)])
        scene.move(np.array([mover], dtype=np.uint32), X[None], opt)
        model.items[mover][1] = X
        fresh = model.build()
        fresh.check_all(opt)
        assert_same_clashes(clash_map(scene.clashes()), clash_map(fresh.clashes()), what=f"drag step {step}")


def test_rigid_group_move():
    rng = np.random.default_rng(51)
    model = random_model(rng, n=50, spread=2.5)
    group = np.array([3, 11, 19, 27, 35], dtype=np.uint32)
    # Put the group members close together and under a rule that applies, so that there
    # are violations *inside* the group whose records must survive the move.
    centre = np.array([200.5, -150.5, 30.5])
    for i in group:
        item = model.items[int(i)]
        item[1][:3, 3] = centre + rng.normal(0, 0.55, 3)
        item[2], item[4], item[5] = 1, 0, 1  # class 1, no assembly group, zone 1: 0.30 m between them
    scene = model.build()
    opt = fc.Options()
    scene.check_all(opt)
    before = clash_map(scene.clashes())
    assert sum(1 for (a, b) in before if a in group and b in group) >= 3
    for step in range(40):
        D = shapes.xform(rng.normal(0, 0.05, 3), rng.normal(0, 0.03, 3))  # one common rigid motion
        pivot = np.eye(4)
        pivot[:3, 3] = model.items[int(group[0])][1][:3, 3]
        G = pivot @ D @ np.linalg.inv(pivot)
        X = np.array([G @ model.items[int(i)][1] for i in group])
        st = scene.move(group, X, opt, rigid_group=True)
        for i, x in zip(group, X):
            model.items[int(i)][1] = x
        fresh = model.build()
        fresh.check_all(opt)
        assert_same_clashes(clash_map(scene.clashes()), clash_map(fresh.clashes()), tol=1e-7, what=f"rigid step {step}")
    # witness points of the kept intra-group records travelled with the group
    cl = scene.clashes()
    inside = inside_exact = 0
    for a, b, d, pa, pb, ex in zip(cl["a"], cl["b"], cl["distance"], cl["pa"], cl["pb"], cl["exact"]):
        if int(a) in group and int(b) in group:
            inside += 1
            inside_exact += int(ex)
            assert abs(np.linalg.norm(pa - pb) - d) < 1e-7
            for inst, p in ((a, pa), (b, pb)):
                Xi = scene.transform(int(inst))
                local = (p - Xi[:3, 3]) @ Xi[:3, :3]
                assert scene.mesh(scene.mesh_of(int(inst))).point_distance(local[None, :])[0] < 1e-7
    print(f"\n[rigid group] violations before={len(before)} after={scene.num_clashes} intra-group records checked={inside}")
    assert inside >= 3 and inside_exact >= 1

    # A move declared rigid that is not rigid must be detected and handled correctly.
    X = np.array([model.items[int(i)][1] for i in group])
    X[2, :3, 3] += [0.3, -0.2, 0.1]
    scene.move(group, X, opt, rigid_group=True)
    model.items[int(group[2])][1] = X[2]
    fresh = model.build()
    fresh.check_all(opt)
    assert_same_clashes(clash_map(scene.clashes()), clash_map(fresh.clashes()), what="false rigid claim")


def test_move_rejects_bad_input_without_side_effects():
    rng = np.random.default_rng(61)
    model = random_model(rng, n=12, spread=2.0)
    scene = model.build()
    scene.check_all()
    before = clash_map(scene.clashes())
    X = np.array([model.items[0][1], model.items[0][1]])
    with pytest.raises(ValueError):
        scene.move(np.array([0, 0], dtype=np.uint32), X)
    with pytest.raises(ValueError):
        scene.move(np.array([0, 999], dtype=np.uint32), X)
    bad = model.items[0][1].copy()
    bad[:3, :3] *= 1.5  # scaling is not a rigid placement
    with pytest.raises(ValueError):
        scene.move(np.array([0], dtype=np.uint32), bad[None])
    assert clash_map(scene.clashes()) == before


def test_bad_placements_are_refused_not_ignored():
    """A placement with a NaN or an infinite coordinate must raise.  If it were accepted the
    object would drop out of every bounding-box test, and with it out of the check: the
    violation it is part of would silently disappear."""
    scene = fc.Scene()
    box = scene.add_mesh(fc.Mesh(*shapes.box((1, 1, 1))))
    scene.set_rule(0, 0, clearance=0.5, policy=CHECK)
    scene.add_instance(box, shapes.xform((0, 0, 0)), cls=0)
    b = scene.add_instance(box, shapes.xform((1.2, 0, 0)), cls=0)  # 0.2 m apart, 0.5 m required
    scene.check_all()
    before = clash_map(scene.clashes())
    assert before[(0, 1)][0] == S_CLEARANCE
    good = shapes.xform((1.2, 0, 0))
    ids = np.array([b], dtype=np.uint32)

    def variants():
        for value in (np.nan, np.inf, -np.inf, 1e300):
            X = good.copy()
            X[0, 3] = value  # translation
            yield X
        X = good.copy()
        X[1, 1] = np.nan  # rotation
        yield X
        X = good.copy()
        X[3] = (0, 0, 0, 2.0)  # a homogeneous scale of one half
        yield X
        X = good.copy()
        X[3, 0] = 0.1  # a projective term
        yield X
        X = good.copy()
        X[:3, :3] = np.diag([1.0, 1.0, -1.0])  # a mirror image
        yield X

    n = 0
    for X in variants():
        n += 1
        with pytest.raises(ValueError):
            scene.move(ids, X[None])
        with pytest.raises(ValueError):
            scene.add_instance(box, X, cls=0)
        with pytest.raises(ValueError):
            scene.insert(box, X, cls=0)
        with pytest.raises(ValueError):
            scene.drag(ids, np.stack([good, X])[:, None], fc.Options(), False)
    assert n == 8
    assert scene.num_instances == 2, "a refused placement must not leave an object behind"
    assert clash_map(scene.clashes()) == before, "a refused placement must not change the result"
    scene.check_all()
    assert clash_map(scene.clashes()) == before
    scene.move(ids, shapes.xform((1.6, 0, 0))[None])  # and the scene still works
    assert scene.num_clashes == 0


def test_insert_and_remove_while_editing():
    """An editor also adds and deletes objects.  After any mix of insert / remove / move
    the violation set must be what a from-scratch check of the surviving objects gives."""
    rng = np.random.default_rng(71)
    spread = 2.5
    model = random_model(rng, n=40, spread=spread)
    scene = model.build()
    opt = fc.Options()
    scene.check_all(opt)
    alive = [True] * len(model.items)
    n_ins = n_rem = 0

    def compare(what):
        ids = [i for i, a in enumerate(alive) if a]
        fresh_model = Model(model.meshes, model.rules)
        fresh_model.items = [model.items[i] for i in ids]
        fresh = fresh_model.build()
        fresh.check_all(opt)
        ref = {(ids[a], ids[b]): v for (a, b), v in clash_map(fresh.clashes()).items()}
        assert_same_clashes(clash_map(scene.clashes()), ref, what=what)
        assert scene.tree_valid()

    for step in range(220):
        r = rng.random()
        live = [i for i, a in enumerate(alive) if a]
        if r < 0.25:  # insert
            X = shapes.random_rotation(rng)
            X[:3, 3] = rng.uniform(-spread, spread, 3) + np.array([200.0, -150.0, 30.0])
            item = [int(rng.integers(len(model.meshes))), X, int(rng.integers(0, 4)), float(rng.choice([0.0, 0.05, 0.25])),
                    int(rng.choice([0, 0, 1, 2])), int(rng.choice([0, 1, 2]))]
            new = scene.insert(item[0], X, cls=item[2], clearance=item[3], group=item[4], zone=item[5], options=opt)
            assert new == len(model.items)
            model.items.append(item)
            alive.append(True)
            n_ins += 1
        elif r < 0.45 and len(live) > 10:  # remove
            i = int(rng.choice(live))
            scene.remove_instance(i)
            alive[i] = False
            assert not scene.alive(i)
            n_rem += 1
        else:  # move a few
            ids = rng.choice(live, size=min(len(live), 1 if rng.random() < 0.7 else 3), replace=False)
            X = _random_move(rng, model, ids, spread)
            scene.move(ids.astype(np.uint32), X, opt)
            for i, x in zip(ids, X):
                model.items[int(i)][1] = x
        if step % 9 == 8:
            compare(f"step {step}")
    compare("final")
    dead = next(i for i, a in enumerate(alive) if not a)
    with pytest.raises(ValueError):
        scene.move(np.array([dead], dtype=np.uint32), model.items[dead][1][None])
    with pytest.raises(ValueError):
        scene.remove_instance(dead)
    # a full check after all that editing gives the same set again
    before = clash_map(scene.clashes())
    scene.check_all(opt)
    assert_same_clashes(clash_map(scene.clashes()), before, what="check_all after editing")
    print(f"\n[insert / remove] {n_ins} inserted, {n_rem} removed, {sum(alive)} objects left, {scene.num_clashes} violations")
