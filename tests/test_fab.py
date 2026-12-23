"""End-to-end ground truth on the synthetic multi-storey fab.

The generated plant is clean by construction, so the checker must report nothing
although the plant is full of legitimate contacts; after known defects are injected
it must report exactly those, through the static path, through the incremental path,
and wherever in space (and however rotated) the plant is placed."""
import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes
from helpers import clash_map

STATUS = {1: "CLEARANCE", 2: "CONTACT", 3: "HARD", 4: "CONTAINED", 5: "UNKNOWN"}
WORLD = shapes.xform((1234.5, -987.25, 55.125), (0.3, -0.2, 1.1))  # tilted, a kilometre from the origin


@pytest.fixture(scope="module")
def plant():
    return fab.make_fab(**fab.SIZES["S"])


@pytest.fixture(scope="module")
def broken(plant):
    bad = plant.copy()
    expected, moved, added = fab.inject_violations(bad)
    return bad, expected, moved, added


def found(scene):
    return {k: (STATUS[v[0]], v[1]) for k, v in clash_map(scene.clashes()).items()}


def describe(model, pair):
    a, b = pair
    return f"{model.tag[a]}#{a}(floor {model.floor[a]}) x {model.tag[b]}#{b}(floor {model.floor[b]})"


def assert_expected(model, got, expected, tol=1e-9):
    exp = {(e["a"], e["b"]): e for e in expected}
    extra = [(describe(model, k), got[k]) for k in set(got) - set(exp)]
    missing = [(describe(model, k), exp[k]["why"]) for k in set(exp) - set(got)]
    assert not extra and not missing, f"unexpected: {extra}\nmissing: {missing}"
    for k, e in exp.items():
        assert got[k][0] == e["status"], (describe(model, k), e["why"], got[k])
        if e["distance"] is not None:
            assert abs(got[k][1] - e["distance"]) < tol, (describe(model, k), e["why"], got[k][1], e["distance"])


def test_clean_plant_has_no_violation(plant):
    scene = plant.build()
    st = scene.check_all()
    info = plant.summary()
    print(f"\n[clean plant] {info['objects']} objects, {info['world_triangles']} triangles, {st['candidates']} candidate pairs -> {st['clashes']} violations")
    assert scene.num_clashes == 0, [(describe(plant, k), v) for k, v in list(found(scene).items())[:10]]
    assert scene.tree_valid()

    # How much legitimate contact was that?  Forbid contact everywhere and count.
    strict = plant.copy()
    strict.rules = [(a, b, c, fc.Policy.CHECK if p == fc.Policy.ALLOW_CONTACT else p, z) for a, b, c, p, z in plant.rules]
    s2 = strict.build()
    s2.check_all()
    kinds = [v[0] for v in found(s2).values()]
    print(f"[clean plant] resting / abutting contacts that had to be told apart from penetration: {kinds.count('CONTACT')}")
    assert kinds.count("CONTACT") > 300 and set(kinds) == {"CONTACT"}


def test_injected_defects_are_reported_exactly(broken):
    bad, expected, moved, added = broken
    assert len(expected) >= 11, expected
    scene = bad.build()
    scene.check_all()
    got = found(scene)
    assert_expected(bad, got, expected)
    print("\n[injected defects]")
    for e in expected:
        d = got[(e["a"], e["b"])][1]
        print(f"   {e['status']:9s} {d:8.4f} m  {e['why']}")


def test_injected_defects_through_the_editing_path(plant, broken):
    bad, expected, moved, added = broken
    scene = plant.build()
    scene.check_all()
    for i in added:
        assert scene.add_instance(bad.mesh[i], bad.xf[i], bad.cls[i], bad.clearance[i], bad.group[i], bad.zone[i]) == i
    ids = np.array(moved + added, dtype=np.uint32)
    scene.move(ids, np.array([bad.xf[i] for i in ids]))
    assert_expected(bad, found(scene), expected)
    # Undo the edits one at a time: afterwards only the added objects are still wrong.
    for i in moved:
        scene.move(np.array([i], dtype=np.uint32), plant.xf[i][None])
    left = [e for e in expected if e["a"] in added or e["b"] in added]
    assert_expected(bad, found(scene), left)
    assert scene.tree_valid()


def test_results_do_not_depend_on_where_the_plant_is(plant, broken):
    scene = plant.build(world=WORLD)
    scene.check_all()
    assert scene.num_clashes == 0, [(describe(plant, k), v) for k, v in list(found(scene).items())[:10]]
    bad, expected, _, _ = broken
    scene = bad.build(world=WORLD)
    scene.check_all()
    assert_expected(bad, found(scene), expected, tol=1e-8)


def test_lift_car_passing_a_sensitive_instrument(plant):
    """Cross-floor and dynamic at once: the instrument next to the shaft is fine while
    the car is parked at the bottom, and inside the car's field distance when it passes."""
    f, i, j = plant.meta["lift_sensitive"]
    lot = next(L for L in plant.lots if L["floor"] == f and L["cell"] == (i, j))
    inst = lot["tools"][0]["id"]
    lift = plant.meta["lifts"][0]
    car = lift["car"]
    scene = plant.build()
    scene.check_all()
    assert scene.num_clashes == 0
    car_mesh, inst_mesh = plant.meshes[plant.mesh[car]], plant.meshes[plant.mesh[inst]]
    states = []
    zs = np.linspace(lift["z_min"], lift["z_max"], 161)
    for z in zs:
        X = shapes.yaw4(0, (lift["x"], lift["y"], z))
        scene.move(np.array([car], dtype=np.uint32), X[None])
        d = fc.pair_distance(car_mesh, X, inst_mesh, plant.xf[inst])["dist"]
        got = found(scene)
        if d < fab.D_LIFT - 1e-6:
            assert set(got) == {(min(car, inst), max(car, inst))} and got[(min(car, inst), max(car, inst))][0] == "CLEARANCE", (z, d, got)
            assert abs(got[(min(car, inst), max(car, inst))][1] - d) < 1e-9
        elif d > fab.D_LIFT + 1e-6:
            assert not got, (z, d, got)
        states.append(d < fab.D_LIFT)
    first = zs[states.index(True)]
    print(f"\n[lift] instrument on storey {f}: clear while the car is below z = {first:.2f} m, violated on {sum(states)} of {len(states)} positions")
    assert not states[0] and any(states)
