"""The edit transaction layer on the synthetic fab.

A Scene that protects margins keeps an object's own clearance where its class may be
touched.  The fab therefore names the contacts each tool is meant to have (its lines, its
work area, its slab); these tests check that this is enough for the Editor to handle the
precision instruments, and that it gives nothing else away."""
import numpy as np
import pytest

import fabclash as fc
from fabclash import fab
from fabclash.shapes import box, xform

ALLOW, CHECK = fc.Policy.ALLOW_CONTACT, fc.Policy.CHECK


@pytest.fixture(scope="module")
def plant():
    m = fab.make_fab(**fab.SIZES["S"])
    s = m.build()
    o = fc.Options(threads=4)
    s.check_all(o)
    assert s.num_clashes == 0
    tools = [t for lot in m.lots for t in lot.get("tools", []) if t["cls"] == fab.PRECISION]
    assert len(tools) >= 3
    return m, s, o, tools


def _goals(m, editor, tool, dx=0.0, yaw=0.0):
    ids = [tool["id"], tool["access"], *tool["hookups"]]
    c = np.array(m.xf[tool["id"]])[:3, 3]
    to, back = np.eye(4), np.eye(4)
    to[:3, 3], back[:3, 3] = c, -c
    M = xform((dx, 0.0, 0.0)) @ to @ xform(rpy=(0.0, 0.0, yaw)) @ back
    return ids, {int(i): M @ np.array(editor.transform(int(i))) for i in ids}


def test_a_named_contact_waives_the_margin_for_that_pair_only():
    s = fc.Scene()
    cube = s.add_mesh(fc.Mesh(*box()))
    s.set_rule(0, 0, 0.0, ALLOW)
    a = s.add_instance(cube, xform((0.0, 0.0, 0.0)), 0, clearance=0.4)  # carries its own clearance
    b = s.add_instance(cube, xform((1.0, 0.0, 0.0)), 0)  # touches a: the intended neighbour
    c = s.add_instance(cube, xform((-1.0, 0.0, 0.0)), 0)  # touches a as well, not declared
    d = s.add_instance(cube, xform((0.0, 1.2, 0.0)), 0)  # 0.2 m from a, not declared
    o = fc.Options(threads=1)
    s.check_all(o)
    assert s.num_clashes == 0  # the plain scene asks nothing of pairs that may touch

    p = s.fork(protect_margins=True)
    p.check_all(o)
    got = {(int(x), int(y)) for x, y in zip(p.clashes()["a"], p.clashes()["b"])}
    assert got == {(a, b), (a, c), (a, d)}

    s.set_pair_policy(a, b, ALLOW)
    s.check_all(o)
    assert s.num_clashes == 0
    assert s.rule_for(a, b) == (0.0, ALLOW)
    p = s.fork(protect_margins=True)  # the declaration travels with the copy
    p.check_all(o)
    got = {(int(x), int(y)): int(st) for x, y, st in zip(p.clashes()["a"], p.clashes()["b"], p.clashes()["status"])}
    assert set(got) == {(a, c), (a, d)}
    assert p.rule_for(a, b) == (0.0, ALLOW)
    assert p.rule_for(a, c) == (0.4, CHECK) and p.rule_for(a, d) == (0.4, CHECK)

    # the declared pair is still a contact rule: pushed 2 mm into each other it is a collision
    p.move(np.array([b], dtype=np.uint32), xform((0.998, 0.0, 0.0))[None], o)
    got = {(int(x), int(y)): int(st) for x, y, st in zip(p.clashes()["a"], p.clashes()["b"], p.clashes()["status"])}
    assert got[(a, b)] == 3

    # the same holds for a tolerance instead of a clearance
    t = fc.Scene()
    cube = t.add_mesh(fc.Mesh(*box()))
    t.set_rule(0, 0, 0.0, ALLOW)
    a = t.add_instance(cube, xform((0.0, 0.0, 0.0)), 0, tolerance=0.002)
    b = t.add_instance(cube, xform((1.0, 0.0, 0.0)), 0)
    c = t.add_instance(cube, xform((-1.0, 0.0, 0.0)), 0)
    t.set_pair_policy(a, b, ALLOW)
    p = t.fork(protect_margins=True)
    p.check_all(o)
    assert {(int(x), int(y)) for x, y in zip(p.clashes()["a"], p.clashes()["b"])} == {(a, c)}


def test_the_fab_names_only_contacts_its_class_rules_allow(plant):
    m, s, o, tools = plant
    named = set(m.intended_contacts())
    assert named and named <= set(m.contacts)
    expect = set()
    for t in tools:
        expect.add((t["id"], t["access"]))
        expect.update((t["id"], k) for k in t["hookups"])
    slabs = named - expect
    assert expect <= named and len(slabs) == len(tools)
    for a, b in slabs:
        assert m.tag[a] == "slab" and m.cls[b] == fab.PRECISION
    for a, b in named:  # every named pair really is in contact range and involves an instrument
        assert fab.PRECISION in (m.cls[a], m.cls[b])
        assert s.rule_for(a, b) == (0.0, ALLOW)

    # a class rule that asks for a distance is never relaxed by the declarations
    strict = m.copy()
    strict.rules = [(a, b, 0.3, CHECK, z) if (a, b) == (fab.PRECISION, fab.PIPE) else (a, b, c, p, z) for a, b, c, p, z in m.rules]
    left = strict.intended_contacts()
    assert left and all(fab.PIPE not in (m.cls[a], m.cls[b]) for a, b in left)
    t = tools[0]
    assert t["hookups"] and strict.build().rule_for(t["id"], t["hookups"][0])[1] == CHECK


def test_editor_starts_clean_on_the_fab_and_agrees_with_the_plain_sweep(plant):
    m, s, o, tools = plant
    e = fc.Editor(s, o, strict_assets=False)
    assert len(e.clashes()["a"]) == 0
    seen = set()
    for t in tools:
        for kw in (dict(dx=0.05), dict(dx=2.0), dict(yaw=np.radians(2.0)), dict(yaw=np.radians(30.0))):
            ids, goals = _goals(m, e, t, **kw)
            r = e.preview(e.revision, goals)
            p = s.sweep(np.array(ids, dtype=np.uint32), np.stack([goals[int(i)] for i in ids]), o)
            plain = "CLEAR" if p["clear"] else "BLOCKED" if p["certified"] else "REVIEW"
            assert r["status"] == plain
            if r["status"] == "CLEAR":  # the instrument's own lines and work area travel with it
                assert r["sweep"]["rigid"] >= 1 and r["sweep"]["sampled"] == 0
            seen.add(r["status"])
    assert seen == {"CLEAR", "BLOCKED"}  # a small move passes, 2 m runs the lines into the slab
    assert e.revision == 0


def test_instruments_can_be_committed_and_put_back(plant):
    m, s, o, tools = plant
    e = fc.Editor(s, o, strict_assets=False)
    moved = 0
    for t in tools:
        ids, goals = _goals(m, e, t, dx=0.05)
        before = {i: np.array(e.transform(i)) for i in goals}
        v = e.revision
        if e.preview(v, goals)["status"] != "CLEAR":
            assert e.commit(v, goals)["status"] == "BLOCKED" and e.revision == v
            continue
        r = e.commit(v, goals)
        assert r["status"] == "ACCEPTED" and r["revision"] == v + 1 and r["clashes"] == 0
        assert np.allclose(e.transform(t["id"]), goals[t["id"]], atol=1e-12, rtol=0)
        assert e.commit(e.revision, before)["status"] == "ACCEPTED"
        for i, X in before.items():
            assert np.allclose(e.transform(i), X, atol=1e-12, rtol=0)
        moved += 1
    assert moved >= len(tools) - 2 and len(e.clashes()["a"]) == 0
    assert s.num_clashes == 0  # the scene the Editor was made from is untouched
    assert np.array_equal(s.transform(tools[0]["id"]), np.array(m.xf[tools[0]["id"]]))


def test_the_instruments_clearance_still_holds_against_everything_else(plant):
    m, s, o, tools = plant
    t = tools[len(tools) // 2]
    lo, hi = m.world_box(t["id"])
    need = m.clearance[t["id"]]
    assert need >= 0.8
    # somebody else's line, stood on end 0.3 m beside the instrument, clear of the floor
    other = next(k for k in range(len(m)) if m.tag[k] == "hookup" and k not in t["hookups"] and (t["id"], k) not in m.contacts)
    X = np.array(m.xf[other])
    blo, bhi = m.world_box(other)
    X[:3, 3] += np.array([hi[0] + 0.3 - blo[0], 0.5 * (lo[1] + hi[1]) - 0.5 * (blo[1] + bhi[1]), lo[2] + 0.5 - blo[2]])
    moved = m.copy()
    moved.xf[other] = X
    s2 = moved.build()
    s2.check_all(o)
    plain = {(int(a), int(b)) for a, b in zip(s2.clashes()["a"], s2.clashes()["b"])}
    pair = (min(other, t["id"]), max(other, t["id"]))
    assert pair not in plain  # the class rule lets pipes touch instruments
    e = fc.Editor(s2, o, strict_assets=False)
    c = e.clashes()
    got = {(int(a), int(b)): (int(st), float(d)) for a, b, st, d in zip(c["a"], c["b"], c["status"], c["distance"])}
    assert pair in got and got[pair][0] == 1 and 0.25 < got[pair][1] < 0.35  # 0.3 m where 0.8 m or more is required
    assert e.preview(e.revision, {t["id"]: np.array(e.transform(t["id"]))})["status"] == "BLOCKED"
