"""Continuous check of a planned motion (Scene.sweep).

The reference is dense sampling of the same screw motion with the plain distance query:
slow, and blind between samples, but independent of the advancement logic.
"""

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes
from helpers import ALLOW, CHECK, S_CLEARANCE, S_CONTACT, S_HARD

OPT = fc.Options()


def T(x=0.0, y=0.0, z=0.0, yaw=0.0, pitch=0.0):
    return shapes.xform((x, y, z), (0.0, pitch, yaw))


def scene_of(parts, rules=()):
    """parts: list of ((V, T), xf, cls)."""
    s = fc.Scene()
    for a, b, clr, pol in rules:
        s.set_rule(a, b, clr, pol)
    for (V, Tr), xf, cls in parts:
        s.add_instance(s.add_mesh(fc.Mesh(V, Tr)), xf, cls)
    return s


def dist(s, a, b, xa, xb):
    r = fc.pair_distance(s.mesh(s.mesh_of(a)), xa, s.mesh(s.mesh_of(b)), xb)
    return r["dist"]


def test_tunnelling_through_a_thin_wall_is_caught():
    wall = shapes.box((0.05, 4.0, 3.0), center=(3.025, 0.0, 1.5))
    cart = shapes.box((0.5, 0.5, 0.5))
    for clr in (0.0, 0.1):
        s = scene_of([(wall, T(), 0), (cart, T(0, 0, 1.0), 1)], [(0, 1, clr, CHECK)])
        s.check_all(OPT)
        ids, goal = np.array([1], dtype=np.uint32), T(7.0, 0, 1.0)[None]
        r = s.sweep(ids, goal, OPT)
        # both ends are fine, so a check of placements alone sees nothing
        s2 = scene_of([(wall, T(), 0), (cart, T(0, 0, 1.0), 1)], [(0, 1, clr, CHECK)])
        s2.check_all(OPT)
        s2.move(ids, goal, OPT)
        assert s2.num_clashes == 0
        assert r["certified"] and len(r["hits"]["t"]) == 1 and r["pairs"] == 1
        t = r["hits"]["t"][0]
        expect = (
            3.0 - 0.25 - clr
        )  # where the cart's centre is when its face reaches the limit
        assert 0.0 <= expect - 7.0 * t <= 1.1e-5
        assert r["t_safe"] == t and r["hits"]["t_clear"][0] == t
        assert r["hits"]["status"][0] == (S_CLEARANCE if clr > 0 else S_CONTACT)
        need = max(clr - OPT.eps_clear, OPT.eps_touch)
        assert need < r["hits"]["distance"][0] <= need + 1e-5
        # the reported pose is a clear one: moving there leaves the scene clean
        s.move(ids, fc.screw_pose(s.transform(1), goal[0], t)[None], OPT)
        assert s.num_clashes == 0
        # nothing in the way: the whole path is proven
        r = s.sweep(ids, T(2.0, 0, 1.0)[None], OPT)
        assert r["t_safe"] == 1.0 and len(r["hits"]["t"]) == 0


def test_rotation_about_a_pivot():
    arm = shapes.box(
        (1.0, 0.04, 0.04), center=(0.5, 0.0, 0.0)
    )  # from the pivot out to x = 1
    post = shapes.box((0.1, 0.1, 0.5), center=(0.95, 0.0, 0.0))
    s = scene_of([(arm, T(yaw=-np.pi / 4), 0), (post, T(), 1)], [(0, 1, 0.0, CHECK)])
    s.check_all(OPT)
    assert s.num_clashes == 0
    goal = T(yaw=np.pi / 4)
    r = s.sweep(np.array([0], dtype=np.uint32), goal[None], OPT)
    assert r["certified"] and len(r["hits"]["t"]) == 1
    t = r["hits"]["t"][0]
    # dense sampling of the same motion
    x0 = s.transform(0)
    ts = np.linspace(0, 1, 4001)
    d = np.array([dist(s, 0, 1, fc.screw_pose(x0, goal, u), T()) for u in ts])
    first = ts[np.argmax(d <= OPT.eps_touch)]
    assert d[ts < t].min() > OPT.eps_touch  # clear before the reported parameter
    assert t <= first <= t + 2.0 / 4000 + 1e-4
    # the pose keeps the pivot fixed: a turn, not a chord
    mid = fc.screw_pose(x0, goal, 0.5)
    assert np.allclose(mid, T(yaw=0.0), atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_random_screw_motions_against_dense_sampling(seed):
    rng = np.random.default_rng(100 + seed)
    lib = [
        shapes.box(rng.uniform(0.3, 1.2, 3)),
        shapes.cylinder(0.25, 1.5, seg=10),
        shapes.torus(0.6, 0.15, nu=12, nv=6),
        shapes.sphere(0.4, nu=10, nv=5),
    ]
    parts = []
    for _ in range(14):
        X = shapes.random_rotation(rng)
        X[:3, 3] = rng.uniform(-3, 3, 3)
        parts.append((lib[rng.integers(len(lib))], X, int(rng.integers(2))))
    s = scene_of(parts, [(0, 0, 0.0, CHECK), (0, 1, 0.08, CHECK), (1, 1, 0.2, CHECK)])
    s.check_all(OPT)
    start_bad = {(int(a), int(b)) for a, b in zip(s.clashes()["a"], s.clashes()["b"])}
    for mover in range(4):
        goal = shapes.random_rotation(rng)
        goal[:3, 3] = rng.uniform(-3, 3, 3)
        ids = np.array([mover], dtype=np.uint32)
        r = s.sweep(ids, goal[None], OPT, first_only=False)
        init = {(int(a), int(b)) for a, b in zip(r["initial"]["a"], r["initial"]["b"])}
        assert init == {p for p in start_bad if mover in p}
        hits = {
            (int(a), int(b)): float(t)
            for a, b, t in zip(r["hits"]["a"], r["hits"]["b"], r["hits"]["t"])
        }
        assert list(r["hits"]["t"]) == sorted(r["hits"]["t"])
        x0 = s.transform(mover)
        ts = np.linspace(0, 1, 301)
        for other in range(len(parts)):
            if other == mover:
                continue
            key = (min(mover, other), max(mover, other))
            if key in init:
                continue
            req, _ = s.rule_for(*key)
            need = max(req - OPT.eps_clear, OPT.eps_touch)
            d = np.array(
                [
                    dist(
                        s, mover, other, fc.screw_pose(x0, goal, u), s.transform(other)
                    )
                    for u in ts
                ]
            )
            if key in hits:
                t = hits[key]
                assert (
                    d[ts < t].min(initial=np.inf) > need
                )  # sound: nothing before the event
                dt = dist(
                    s, mover, other, fc.screw_pose(x0, goal, t), s.transform(other)
                )
                assert need < dt <= need + 1.01e-5  # and the event is at the limit
            else:
                assert (
                    d.min() > need
                )  # complete: a pair without an event never reaches its limit
        r1 = s.sweep(ids, goal[None], OPT)
        cert = [t for t, c in zip(r["hits"]["t"], r["hits"]["certified"])]
        assert r1["t_safe"] == (min(cert) if cert else 1.0)
        assert r["sampled"] == 0


def test_common_motion_reports_existing_violations_without_implicit_exemptions():
    a = shapes.box((1, 1, 1))
    b = shapes.box(
        (0.2, 0.2, 2.0)
    )  # a pipe stuck through the first box: a violation, but not a new one
    wall = shapes.box((0.1, 6, 6), center=(4.0, 0, 0))
    s = scene_of(
        [(a, T(), 0), (b, T(), 0), (wall, T(), 1)],
        [(0, 0, 0.0, CHECK), (0, 1, 0.0, CHECK)],
    )
    s.check_all(OPT)
    assert s.num_clashes == 1
    ids = np.array([0, 1], dtype=np.uint32)
    D = T(6.0, 0.3, 0.0, yaw=0.7)
    r = s.sweep(ids, np.stack([D @ T(), D @ T()]), OPT, first_only=False)
    assert list(zip(r["initial"]["a"], r["initial"]["b"])) == [(0, 1)]
    assert not r["clear"]
    assert {(int(x), int(y)) for x, y in zip(r["hits"]["a"], r["hits"]["b"])} == {
        (0, 2),
        (1, 2),
    }
    # Different motions must report the same initial overlap.
    r = s.sweep(ids, np.stack([T(1.0), T(-1.0)]), OPT, first_only=False)
    assert [(int(x), int(y)) for x, y in zip(r["initial"]["a"], r["initial"]["b"])] == [
        (0, 1)
    ]


def test_two_movers_meeting_half_way():
    box = shapes.box((1, 1, 1))
    s = scene_of([(box, T(-3.0), 0), (box, T(3.0), 0)], [(0, 0, 0.0, CHECK)])
    s.check_all(OPT)
    r = s.sweep(
        np.array([0, 1], dtype=np.uint32), np.stack([T(3.0), T(-3.0)]), OPT
    )  # they swap places
    assert len(r["hits"]["t"]) == 1
    assert (
        abs(r["hits"]["t"][0] - 2.5 / 6.0) < 1e-5
    )  # faces 5 m apart, closing at 12 m per unit


def test_resting_contact():
    floor = shapes.box((10, 10, 0.5), center=(0, 0, -0.25))
    column = shapes.box((0.5, 0.5, 3.0), center=(3.0, 0, 1.5))
    tool = shapes.box((1, 1, 1), center=(0, 0, 0.5))
    rules = [(0, 1, 0.0, ALLOW), (0, 0, 0.0, fc.Policy.IGNORE)]
    s = scene_of([(floor, T(), 0), (column, T(), 0), (tool, T(), 1)], rules)
    s.check_all(OPT)
    assert s.num_clashes == 0
    ids = np.array([2], dtype=np.uint32)
    # sliding and turning on the floor: proven by the plane between them
    r = s.sweep(ids, T(1.0, 2.0, 0.0, yaw=1.0)[None], OPT)
    assert (
        r["t_safe"] == 1.0
        and r["certified"]
        and r["resting"] == 1
        and r["sampled"] == 0
    )
    # into the column: first contact is the event, although contact itself is allowed there
    r = s.sweep(ids, T(4.0)[None], OPT)
    assert r["certified"] and r["resting"] == 1
    assert (
        abs(4.0 * r["hits"]["t"][0] - 2.25) < 1.1e-5
        and r["hits"]["status"][0] == S_CONTACT
    )
    assert (int(r["hits"]["a"][0]), int(r["hits"]["b"][0])) == (1, 2)
    # pushed down into the floor: no plane proves anything, the samples find the penetration
    r = s.sweep(ids, T(0, 0, -0.2)[None], OPT)
    assert not r["certified"] and r["sampled"] == 1
    assert r["hits"]["status"][0] == S_HARD and not r["hits"]["certified"][0]
    assert (
        r["hits"]["t"][0] <= 0.01 / 0.2 + 1e-12
        and r["t_safe"] == r["hits"]["t_clear"][0] < r["hits"]["t"][0]
    )
    # lifted off: sampled until it is clear of the floor, certified from there on
    r = s.sweep(ids, T(0, 0, 1.0)[None], OPT)
    assert (
        r["t_safe"] == 1.0
        and r["sampled"] == 1
        and not r["certified"]
        and len(r["hits"]["t"]) == 0
    )


def test_a_pair_at_its_limit_can_be_moved_away_or_in():
    box = shapes.box((1, 1, 1))
    s = scene_of(
        [(box, T(), 0), (box, T(1.6), 0)], [(0, 0, 0.6, CHECK)]
    )  # exactly at the required 0.6 m
    s.check_all(OPT)
    assert s.num_clashes == 0
    ids = np.array([1], dtype=np.uint32)
    r = s.sweep(ids, T(3.0)[None], OPT)
    assert r["t_safe"] == 1.0 and len(r["hits"]["t"]) == 0 and r["sampled"] == 1
    r = s.sweep(ids, T(1.0)[None], OPT)
    assert (
        len(r["hits"]["t"]) == 1
        and r["hits"]["status"][0] == S_CLEARANCE
        and not r["hits"]["certified"][0]
    )
    assert r["t_safe"] == 0.0


def test_bad_input_is_refused():
    box = shapes.box((1, 1, 1))
    s = scene_of([(box, T(), 0), (box, T(3.0), 0)])
    with pytest.raises(ValueError):
        s.sweep(np.array([0, 0], dtype=np.uint32), np.stack([T(), T()]), OPT)
    with pytest.raises(ValueError):
        s.sweep(np.array([5], dtype=np.uint32), T()[None], OPT)
    with pytest.raises(ValueError):
        s.sweep(np.array([0], dtype=np.uint32), T()[None], OPT, tol=0.0)
    bad = T()
    bad[0, 3] = np.nan
    with pytest.raises(ValueError):
        s.sweep(np.array([0], dtype=np.uint32), bad[None], OPT)


def test_tool_with_hookups_in_the_plant():
    """The drag from the report: a tool with its work area and hook-up lines, pushed
    sideways.  Stepping in 5 mm found the first violation between 0.185 and 0.190 m."""
    m = fab.make_fab(**fab.SIZES["S"])
    s = m.build()
    s.check_all(OPT)
    assert s.num_clashes == 0
    lots = [
        L
        for L in m.lots
        if L["kind"] == "cleanroom" and L["content"] == "tool" and not L.get("rotated")
    ]
    tool = lots[len(lots) // 2]["tools"][0]
    ids = np.array([tool["id"], tool["access"], *tool["hookups"]], dtype=np.uint32)
    base = np.stack([m.xf[i] for i in ids])
    goal = base.copy()
    goal[:, 0, 3] += 1.0
    r = s.sweep(ids, goal, OPT)
    assert len(r["hits"]["t"]) >= 1
    t = float(r["hits"]["t"][0])
    # the step-by-step check agrees: clean at the reported parameter, not clean 1 mm later
    for shift, clean in ((t, True), (t + 1e-3, False)):
        X = base.copy()
        X[:, 0, 3] += shift
        s.move(ids, X, OPT, True)
        assert (s.num_clashes == 0) == clean, (shift, s.num_clashes)
    s.move(ids, base, OPT, True)
    assert s.num_clashes == 0


def _turn_about(u, angle):
    """4x4 rotation by `angle` about the unit axis u through the origin."""
    u = np.asarray(u, dtype=float)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    R = np.eye(4)
    R[:3, :3] = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R


@pytest.mark.parametrize(
    "arm, width, eps_depth", [(800.0, 2000.0, None), (10.0, 40.0, 5e-6)]
)
def test_a_turn_about_an_almost_vertical_axis_is_not_waved_through(
    arm, width, eps_depth
):
    """A cube resting on a floor, turned a quarter about an axis through the origin that
    leans by `tilt` radians.  The lean times the arm is how far the cube sinks.  A turn
    about the exact vertical is proven by the floor plane; a turn that sinks the cube
    deeper than eps_depth must never be reported as proven. A fixed angular tolerance
    of 1.4e-6 rad from vertical cannot bound the drop without the lever arm."""
    o = fc.Options()
    if eps_depth is not None:
        o.eps_depth = eps_depth
    ids = np.array([1], dtype=np.uint32)
    for tilt in (0.0, 1e-8, 1e-6, 2e-6, 1e-4):
        A = T(-arm, 0.0, 0.5)
        s = scene_of(
            [
                (shapes.box((width, width, 1.0)), T(0, 0, -0.5), 0),
                (shapes.box((1, 1, 1)), A, 1),
            ],
            [(0, 1, 0.0, ALLOW)],
        )
        s.check_all(o)
        assert s.num_clashes == 0
        goal = _turn_about((tilt, 0.0, np.sqrt(1 - tilt * tilt)), np.pi / 2) @ A
        sink = arm * tilt  # of the centre of the cube's bottom face
        r = s.sweep(ids, goal[None], o)
        s.move(ids, goal[None], o)
        hard = S_HARD in list(s.clashes()["status"])
        assert hard == (sink > 1.3 * o.eps_depth), (tilt, sink)
        if hard:
            assert (
                not r["clear"]
                and not r["certified"]
                and r["resting"] == 0
                and r["t_safe"] < 1.0
            ), (tilt, r)
            assert (
                len(r["hits"]["t"]) == 1
                and r["hits"]["status"][0] == S_HARD
                and r["hits"]["violating"][0]
            )
        if tilt == 0.0 or sink < 0.01 * o.eps_depth:
            assert r["clear"] and r["resting"] == 1 and r["steps"] == 0, (tilt, r)


def test_sinking_in_the_middle_of_a_turn_is_caught_when_the_end_is_fine():
    """Half a turn about a leaning axis: this cube dips 0.8 mm into the floor a quarter of
    the way round and is back on it at the end, so checking the target alone passes."""
    arm, tilt = 800.0, 1e-6
    A = T(0.0, -arm, 0.5)
    s = scene_of(
        [
            (shapes.box((2000.0, 2000.0, 1.0)), T(0, 0, -0.5), 0),
            (shapes.box((1, 1, 1)), A, 1),
        ],
        [(0, 1, 0.0, ALLOW)],
    )
    s.check_all(OPT)
    ids = np.array([1], dtype=np.uint32)
    goal = _turn_about((tilt, 0.0, np.sqrt(1 - tilt * tilt)), np.pi) @ A
    r = s.sweep(ids, goal[None], OPT)
    assert not r["clear"] and not r["certified"] and r["t_safe"] < 0.5
    assert r["hits"]["status"][0] == S_HARD and r["hits"]["violating"][0]
    s.move(ids, fc.screw_pose(A, goal, 0.5)[None], OPT)
    assert list(s.clashes()["status"]) == [S_HARD]  # the middle of the path
    s.move(ids, goal[None], OPT)
    assert s.num_clashes == 0  # the end of the path


def test_an_event_is_a_pair_at_its_limit_not_a_violation():
    """A box passes the corner of another.  With the closest approach 5 um above the
    required 10 mm the path violates nothing, yet with tol = 10 um it stops there: the
    event says "within tol of the limit", and says so (violating is False).  With a finer
    tol the same path is proven clear.  With the closest approach 5 um below the limit
    the path does violate it, and the event comes before the first violating pose."""
    box = shapes.box((1, 1, 1))
    ids = np.array([1], dtype=np.uint32)
    for closest, violates in ((0.010005, False), (0.009995, True)):
        S = 2.0 + np.sqrt(2.0) * closest
        s = scene_of([(box, T(), 0), (box, T(0.0, S, 0.0), 1)], [(0, 1, 0.01, CHECK)])
        s.check_all(OPT)
        x0, goal = T(0.0, S, 0.0), T(S, 0.0, 0.0)
        ts = np.linspace(0, 1, 2001)
        d = np.array([dist(s, 0, 1, T(), fc.screw_pose(x0, goal, u)) for u in ts])
        need = 0.01 - OPT.eps_clear
        assert bool((d <= need).any()) == violates and abs(d.min() - closest) < 1e-9
        r = s.sweep(ids, goal[None], OPT)
        assert r["certified"] and not r["clear"] and len(r["hits"]["t"]) == 1
        t = float(r["hits"]["t"][0])
        assert r["hits"]["status"][0] == S_CLEARANCE and not r["hits"]["violating"][0]
        assert need < r["hits"]["distance"][0] <= need + 1e-5 * 1.0001
        assert r["t_safe"] == t and d[ts <= t].min() > need
        if violates:
            assert ts[d <= need][0] > t
        fine = s.sweep(ids, goal[None], OPT, tol=1e-6)
        assert fine["clear"] == (not violates) and (fine["t_safe"] == 1.0) == (
            not violates
        )
        if violates:
            assert t < fine["hits"]["t"][0] < ts[d <= need][0]


@pytest.mark.parametrize("n", [40, 600])
def test_many_movers_each_on_its_own_path(n):
    """Every object gets its own translation, so every pair of movers is a pair to check.
    The pairs are found by sorting the swept boxes, not by trying all of them; the events
    must be the ones dense sampling of each pair finds."""
    rng = np.random.default_rng(n)
    box = shapes.box((0.5, 0.5, 0.5))
    g = int(np.ceil(np.sqrt(n)))
    pitch = 1.1 if n <= 100 else 3.0
    start = np.stack([T(pitch * (i % g), pitch * (i // g), 0.25) for i in range(n)])
    goal = start.copy()
    goal[:, :2, 3] += rng.uniform(-0.6, 0.6, (n, 2))
    if n > 100:  # a sparse field, and two objects that swap places through each other
        goal[0], goal[1] = start[1], start[0]
    s = fc.Scene()
    s.set_rule(0, 0, 0.05, CHECK)
    m = s.add_mesh(fc.Mesh(*box))
    z = np.zeros(n, dtype=np.uint32)
    s.add_instances(z + m, start, z, np.zeros(n), z, z, np.zeros(n))
    s.check_all(OPT)
    assert s.num_clashes == 0
    ids = np.arange(n, dtype=np.uint32)
    r = s.sweep(ids, goal, OPT, first_only=False)
    hits = {
        (int(a), int(b)): float(t)
        for a, b, t in zip(r["hits"]["a"], r["hits"]["b"], r["hits"]["t"])
    }
    assert r["certified"] and len(r["initial"]["a"]) == 0
    need = 0.05 - OPT.eps_clear
    ts = np.linspace(0, 1, 101)
    # every pair whose swept boxes come near, by brute force
    lo = np.minimum(start[:, :3, 3], goal[:, :3, 3]) - 0.25
    hi = np.maximum(start[:, :3, 3], goal[:, :3, 3]) + 0.25
    near = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if np.all(lo[i] - 0.06 <= hi[j]) and np.all(lo[j] - 0.06 <= hi[i])
    ]
    assert set(hits) <= set(near)
    found = 0
    for i, j in near:
        d = np.array(
            [
                dist(
                    s,
                    i,
                    j,
                    fc.screw_pose(start[i], goal[i], u),
                    fc.screw_pose(start[j], goal[j], u),
                )
                for u in ts
            ]
        )
        if (i, j) in hits:
            assert d[ts < hits[(i, j)]].min(initial=np.inf) > need
            found += 1
        else:
            assert d.min() > need, (i, j, d.min())
    assert found == len(hits) and found >= 1
    if n > 100:
        assert (0, 1) in hits and r[
            "pairs"
        ] < 20 * n  # not the n * (n - 1) / 2 = 179,700 pairs of trying them all
    first = s.sweep(ids, goal, OPT)
    assert first["t_safe"] == min(hits.values()) and not first["clear"]


def _moved_together(parts, rules, D):
    s = scene_of(parts, rules)
    s.check_all(OPT)
    assert s.num_clashes == 0
    start = np.stack([xf for _, xf, _ in parts])
    return (
        s,
        np.arange(len(parts), dtype=np.uint32),
        start,
        np.stack([D @ xf for xf in start]),
    )


@pytest.mark.parametrize(
    "case", ["row shifted", "row turned", "row on a helix", "lifted on a cart"]
)
def test_objects_moved_together_are_settled_at_the_start(case):
    # Two movers on one motion keep their relative placement, so the verdict at the start
    # holds for the whole path: no advancement, no sampling, and the result is a proof.
    # The hard cases are the ones distance alone cannot follow: neighbours standing exactly
    # at their clearance, and a tool resting on the cart that carries it.
    box = shapes.box((1.0, 1.0, 1.0))
    if case == "lifted on a cart":
        parts = [
            (shapes.box((2.0, 1.0, 0.2)), T(0, 0, 0.1), 0),
            (shapes.box((1.0, 0.8, 1.0)), T(0, 0, 0.7), 1),
        ]
        rules = [(0, 1, 0.0, ALLOW)]
        D, pairs = T(0.3, 0.0, 3.0), 1
    else:
        parts = [
            (box, T(100.0 + 1.6 * i, 40.0), 0) for i in range(10)
        ]  # 0.6 m apart, which is what the rule asks for
        rules = [(0, 0, 0.6, CHECK)]
        D = {
            "row shifted": T(0.0, 5.0),
            "row turned": T(yaw=np.pi / 2),
            "row on a helix": T(3.0, -2.0, 1.5, yaw=2.5, pitch=0.4),
        }[case]
        pairs = 9
    s, ids, start, goal = _moved_together(parts, rules, D)
    r = s.sweep(ids, goal, OPT, first_only=False)
    assert r["clear"] and r["certified"] and r["t_safe"] == 1.0
    assert (
        r["pairs"] == pairs
        and r["rigid"] == pairs
        and r["sampled"] == 0
        and r["steps"] <= pairs
    )
    # and it is true: the placements along the path are what they were at the start
    for u in (0.25, 0.5, 0.75, 1.0):
        s.move(
            ids, np.stack([fc.screw_pose(a, b, u) for a, b in zip(start, goal)]), OPT
        )
        s.check_all(OPT)
        assert s.num_clashes == 0


def test_a_violation_between_objects_moved_together_is_reported():
    box = shapes.box((1.0, 1.0, 1.0))
    s = scene_of(
        [(box, T(), 0), (box, T(1.5), 0), (box, T(3.2), 0)], [(0, 0, 0.6, CHECK)]
    )  # 0.5 m and 0.7 m apart
    s.check_all(OPT)
    assert s.num_clashes == 1
    ids = np.arange(3, dtype=np.uint32)
    r = s.sweep(ids, np.stack([T(0, 4.0), T(1.5, 4.0), T(3.2, 4.0)]), OPT)
    assert [(int(a), int(b)) for a, b in zip(r["initial"]["a"], r["initial"]["b"])] == [
        (0, 1)
    ]
    assert (
        not r["clear"]
        and r["certified"]
        and r["t_safe"] == 1.0
        and len(r["hits"]["t"]) == 0
    )


def test_half_a_turn_each_way_is_not_one_motion():
    # The end placements of +(pi - e) and -(pi - e) about one axis differ by a turn of 2e, and
    # the two paths pass through each other.  What decides is the motion, not where it ends.
    box = shapes.box((0.2, 0.2, 0.2))
    for e in (1e-6, 1e-10, 1e-13, 0.0):
        s = scene_of([(box, T(1.0), 0), (box, T(-1.0), 0)], [(0, 0, 0.0, CHECK)])
        s.check_all(OPT)
        start = np.stack([T(1.0), T(-1.0)])
        goal = np.stack([T(yaw=np.pi - e) @ start[0], T(yaw=-(np.pi - e)) @ start[1]])
        r = s.sweep(np.array([0, 1], dtype=np.uint32), goal, OPT)
        d = [
            dist(
                s,
                0,
                1,
                fc.screw_pose(start[0], goal[0], u),
                fc.screw_pose(start[1], goal[1], u),
            )
            for u in np.linspace(0, 1, 201)
        ]
        if (
            min(d) <= OPT.eps_touch
        ):  # they do meet on the way (always, unless the two half turns happen to pick the same side)
            assert not r["clear"] and r["rigid"] == 0 and 0.3 < r["t_safe"] < 0.5
        else:
            assert e == 0.0 and r["clear"]


@pytest.mark.parametrize("closing", [True, False])
def test_almost_the_same_motion_is_followed_at_its_own_speed(closing):
    # Two boxes 100 m from the pivot, 50 um more than their clearance apart, both turned by half
    # a radian; one of them by 2 urad more, which changes the gap by 200 um.  Not one motion, and
    # each object travels 50 m, but one relative to the other travels only a quarter of a millimetre:
    # that is the speed the advancement has to respect, and a handful of steps settle it.
    box = shapes.box((1.0, 1.0, 1.0))
    start = np.stack([T(100.0, 0.0), T(100.0, 1.60005)])
    s = scene_of([(box, start[0], 0), (box, start[1], 0)], [(0, 0, 0.6, CHECK)])
    s.check_all(OPT)
    assert s.num_clashes == 0
    extra = 2e-6 if closing else -2e-6
    goal = np.stack([T(yaw=0.5 + extra) @ start[0], T(yaw=0.5) @ start[1]])
    ids = np.array([0, 1], dtype=np.uint32)
    r = s.sweep(ids, goal, OPT)
    assert r["pairs"] == 1 and r["rigid"] == 0 and r["certified"] and r["steps"] < 40
    need = 0.6 - OPT.eps_clear
    at = lambda u: dist(
        s,
        0,
        1,
        fc.screw_pose(start[0], goal[0], u),
        fc.screw_pose(start[1], goal[1], u),
    )
    if closing:
        assert not r["clear"] and 0.1 < r["t_safe"] < 0.3
        assert (
            not r["hits"]["violating"][0]
            and min(at(u) for u in np.linspace(0, r["t_safe"], 50)) > need
        )
        assert at(1.0) < need
    else:
        assert r["clear"] and min(at(u) for u in np.linspace(0, 1, 50)) > need
