"""Support authorisation, component identity, and committed measurement inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes as sh
from fabclash.support import bind_supports

ALLOW = fc.Policy.ALLOW_CONTACT
SLABS = ("north", "south")
PAIRS = (("machine", "north"), ("machine", "south"))


def _scene():
    s = fc.Scene()
    for rule in fab.default_rules():
        s.set_rule(*rule)
    return s


def _joint():
    s = _scene()
    slab = s.add_mesh(fc.Mesh(*sh.box((8, 8, 0.75))))
    ids = {k: s.add_instance(slab, sh.xform((0, y, -0.375)), fab.STRUCT)
           for k, y in zip(SLABS, (4, -4))}
    ids["machine"] = s.add_instance(s.add_mesh(fc.Mesh(*sh.box())), sh.xform((0, 2, 0.5)), fab.PRECISION, 1.)
    return s, ids


def test_crossing_uses_both_authorised_slabs_and_rejects_vertical_intrusion():
    raw, ids = _joint()
    machine = ids["machine"]
    end = {machine: sh.xform((0, -2, 0.5))}
    down = {machine: sh.xform((0, 2, 0.5 - 10e-6))}

    one, pairs = bind_supports(raw, ids, PAIRS[:1], slab_keys=SLABS)
    assert fc.Editor(one, supports=pairs).preview(0, end)["status"] == "BLOCKED"
    both, pairs = bind_supports(raw, ids, PAIRS, slab_keys=SLABS)
    # The class contact band alone tolerates this intrusion.
    assert fc.Editor(both).preview(0, down)["status"] == "CLEAR"
    ed = fc.Editor(both, supports=pairs)
    snap = fc.measurement_snapshot(ed)
    landing = fc.measure_clearance(snap, machine, ids["north"])
    assert landing["support"] and landing["verdict"] == "CLEAR"
    assert landing["policy"] == "ALLOW_CONTACT" and landing["reason"] == "authorised_support"
    assert ed.preview(0, end)["status"] == "CLEAR"
    for command in (ed.preview, ed.commit):
        result = command(0, down)
        assert (result["status"], result["reason"], ed.revision) == ("BLOCKED", "support", 0)
    assert ed.commit(0, end)["status"] == "ACCEPTED"
    assert ed.commit(1, {machine: sh.xform((0, -2, 0.5 - 10e-6))})["reason"] == "support"

    # An independent pillar at the target must keep the full machine margin.
    pillar = both.add_instance(both.add_mesh(fc.Mesh(*sh.box((0.8, 0.8, 2)))),
                               sh.xform((1.87, -2, 1)), fab.STRUCT)
    both.check_all()
    both.move(np.array([machine], np.uint32), end[machine][None])
    both.check_all()
    row, = fc.clash_table(both)
    assert (row["a"], row["b"], row["status"]) == (machine, pillar, "clearance")
    assert row["distance"] == pytest.approx(0.970)
    assert row["required"] - row["distance"] == pytest.approx(0.030)
    assert raw.pair_policy(machine, ids["north"]) is None


def test_merge_cannot_grant_a_slab_exception_to_a_pillar():
    raw = _scene()
    floor = sh.box((2, 2, 0.2), center=(0, 0, -0.1))
    column = sh.box((0.2, 0.2, 1), center=(0.65, 0, 0.6))
    machine = raw.add_instance(raw.add_mesh(fc.Mesh(*sh.box())), sh.xform((0, 0, 0.5)), fab.PRECISION, 0.1)
    split = raw.fork()
    floor_id = split.add_instance(split.add_mesh(fc.Mesh(*floor)), sh.xform(), fab.STRUCT)
    col = split.add_instance(split.add_mesh(fc.Mesh(*column)), sh.xform(), fab.STRUCT)
    keys = {"tool": machine, "deck": floor_id, "pillar": col}
    with pytest.raises(ValueError, match="declared slab"):
        bind_supports(split, keys, [("tool", "pillar")], slab_keys={"deck"})
    checked, pairs = bind_supports(split, keys, [("tool", "deck")], slab_keys={"deck"})
    ed = fc.Editor(checked, supports=pairs)
    row, = fc.clash_table(ed.snapshot())
    assert (row["a"], row["b"]) == (machine, col)
    assert row["required"] - row["distance"] == pytest.approx(0.050)

    # Same geometry in a single instance. One named policy would hide the shortfall.
    merged = raw.add_instance(raw.add_mesh(fc.Mesh(*sh.merge([floor, column]))), sh.xform(), fab.STRUCT)
    unsafe = raw.fork(protect_margins=True)
    unsafe.set_pair_policy(machine, merged, ALLOW)
    unsafe.check_all()
    assert unsafe.num_clashes == 0
    with pytest.raises(ValueError, match="one horizontal slab"):
        bind_supports(raw, {"tool": machine, "deck": merged}, [("tool", "deck")], slab_keys={"deck"})


def test_replacement_rebinds_source_keys_and_preserves_the_assembly():
    s, ids = _joint()
    tool = ids["machine"]
    # Reimport the machine as a root with a child. The child moves with its root.
    pose, mesh = s.transform(tool), s.mesh_of(tool)
    s.remove_instance(tool)
    tool = ids["machine"] = s.insert(mesh, pose, fab.PRECISION, 1., group=7)
    child = s.insert(mesh, sh.xform((0, 2, 2.5)), fab.TOOL, group=7)
    ed_scene, supports = bind_supports(s, ids, PAIRS, slab_keys=SLABS)
    ed = fc.Editor(ed_scene, supports=supports)
    assert ed.owner(child) == tool
    assert not len(ed.clashes()["a"])

    old = ids["north"]
    slab, xf = s.mesh_of(old), s.transform(old)
    s.remove_instance(old)
    new = s.insert(slab, xf, fab.STRUCT)
    assert new != old
    with pytest.raises(ValueError, match="missing live"):
        bind_supports(s, ids, PAIRS, slab_keys=SLABS)
    ids["north"] = new
    with pytest.raises(ValueError, match="distinct"):
        bind_supports(s, {**ids, "pillar": new}, PAIRS, slab_keys=SLABS)
    assert s.fork(protect_margins=True).rule_for(tool, new) == (1., fc.Policy.CHECK)
    rebound, supports = bind_supports(s, ids, PAIRS, slab_keys=SLABS)
    assert (tool, new) in supports and (tool, old) not in supports
    ed2 = fc.Editor(rebound, supports=supports)
    assert ed2.epoch != ed.epoch and ed2.owner(child) == tool
    assert not len(ed2.clashes()["a"])
    assert ed2.measurement_inputs().scene.rule_for(tool, new) == (0., ALLOW)
    assert ed2.commit(0, {tool: sh.xform((0, -2, 0.5))})["status"] == "ACCEPTED"
    np.testing.assert_allclose(ed2.transform(child)[:3, 3], [0, -2, 2.5])


def test_explicit_support_preserves_public_rules_and_ignores_unrelated_rule_changes():
    s, ids = _joint()
    bound, supports = bind_supports(s, ids, PAIRS, slab_keys=SLABS)
    ed = fc.Editor(bound, fc.Options(eps_clear=2e-9), supports=supports)
    tool, floor = supports[0]
    assert ed.snapshot().rule_for(tool, floor) is None
    state = ed.measurement_inputs()
    assert (state.epoch, state.revision, state.supports) == (ed.epoch, 0, supports)
    assert state.scene.rule_for(tool, floor) == (0., ALLOW)
    assert state.scene.pair_policy(floor, tool) == ALLOW
    state.options.eps_clear = 1e-5
    state.scene.remove_instance(floor)
    assert ed.set_rule(0, fab.STRUCT, fab.PIPE, 0.04)["status"] == "UPDATED"
    assert ed.set_rule(1, fab.PRECISION, fab.STRUCT, 0., ALLOW)["status"] == "UPDATED"
    with pytest.raises(ValueError, match="conflicts"):
        ed.set_rule(2, fab.STRUCT, fab.PRECISION, 0.05)
    other = ed.measurement_inputs()
    assert other.options.eps_clear == 2e-9
    assert other.revision == 2 and other.epoch == state.epoch
    assert other.scene.rule_for(tool, floor) == (0., ALLOW)
    assert ed.snapshot().rule_for(tool, floor) is None


def test_implicit_rule_is_not_frozen_into_an_override():
    s = fc.Scene()
    m = s.add_mesh(fc.Mesh(*sh.box()))
    a = s.add_instance(m, sh.xform((0, 0, 1)))
    b = s.add_instance(m, sh.xform(), 1)
    ed = fc.Editor(s, supports=[(a, b)])
    public = ed.measurement_inputs().scene
    assert public.pair_policy(a, b) is None
    assert public.rule_for(a, b) == (0., fc.Policy.CHECK)
    public.set_rule(0, 1, 0., ALLOW)
    assert public.rule_for(a, b) == (0., ALLOW)
    assert ed.snapshot().rule_for(a, b) is None


def test_grid_support_is_consistent_across_editor_measurements_and_layout():
    ed, ids = fc.load_editor(Path(__file__).resolve().parents[1] / "examples/grid/policy.fab")
    deck, scanner, pump = (ids[key] for key in ("deck", "scanner", "pump_A"))
    sn = fc.measurement_snapshot(ed)

    def pairs(rows):
        return [(r["a"], r["b"]) for r in rows]

    expected = [(scanner, pump)]
    assert pairs(fc.clash_table(ed)) == expected
    assert pairs(fc.scan_plant(sn)["rows"]) == pairs(fc.plant_details(sn)["rows"]) == expected
    for r in (fc.measure_clearance(sn, scanner, deck), fc.measure_interference(sn, deck, scanner)):
        assert r["support"] and r["policy"] == "ALLOW_CONTACT" and r["verdict"] == "CLEAR"
    trial = fc.LayoutTrial(sn, editor=ed)
    change = trial.update({pump: sh.xform((2., 0, .1))})
    assert (change["before_count"], change["after_count"]) == (1, 0)
    fixed, rows = trial.settle(change["target_id"])
    assert rows == fc.plant_details(fixed)["rows"] == []
    assert ed.revision == 0 and ed.measurement_inputs().scene.rule_for(scanner, deck) == (0., fc.Policy.CHECK)


@pytest.mark.parametrize("explicit", [False, True])
def test_invalid_move_revokes_only_affected_support_permissions(explicit):
    s = fc.Scene()
    mesh = s.add_mesh(fc.Mesh(*sh.box()))
    for x in (0, 4):
        for z in (0, 1):
            s.add_instance(mesh, sh.xform((x, 0, z)))
    if explicit:
        for pair in ((1, 0), (3, 2)):
            s.set_pair_policy(*pair, ALLOW)
    ed = fc.Editor(s, supports=[(1, 0), (3, 2)])
    trial = fc.LayoutTrial(fc.measurement_snapshot(ed), editor=ed, motion=True)
    change = trial.update({1: sh.xform((0, 0, .99999)), 3: sh.xform((4.1, 0, 1.))})
    assert not change["support_ok"] and change["before_count"] == 0 and change["after_count"] == 1
    rejected, raw = trial.settle(change["target_id"])
    for rows in (raw, fc.scan_plant(rejected)["rows"]):
        assert [(r["a"], r["b"]) for r in rows] == [(0, 1)]
    assert not fc.measure_clearance(rejected, 1, 0)["support"]
    assert fc.measure_clearance(rejected, 3, 2)["verdict"] == "CLEAR"
    retry = trial.update({1: sh.xform((.1, 0, 1)), 3: sh.xform((4., 0, 1.))})
    assert retry["support_ok"] and retry["after_count"] == 0
    valid, raw = trial.settle(retry["target_id"])
    assert not raw and fc.measure_clearance(valid, 1, 0)["verdict"] == "CLEAR"
    assert ed.measurement_inputs().scene.pair_policy(1, 0) == (ALLOW if explicit else None)


def test_path_sample_rechecks_support_at_sample_height():
    s = fc.Scene()
    mesh = s.add_mesh(fc.Mesh(*sh.box()))
    for z in (0., 1.25):
        s.add_instance(mesh, sh.xform((0, 0, z)))
    s.set_pair_policy(1, 0, ALLOW)
    ed = fc.Editor(s, supports=[(1, 0)])
    trial = fc.LayoutTrial(fc.measurement_snapshot(ed), editor=ed, motion=True)
    change = trial.update({1: sh.xform((0, 0, .75))})
    assert not change["support_ok"]
    sample, raw = trial.settle(change["target_id"], pose_kind="path_sample", t=.5)
    assert not raw and fc.measure_clearance(sample, 1, 0)["support"]
    end, raw = trial.settle(change["target_id"])
    assert len(raw) == 1 and not fc.measure_clearance(end, 1, 0)["support"]


def test_measurement_capture_and_commits_share_one_revision():
    s = fc.Scene()
    body = s.add_instance(s.add_mesh(fc.Mesh(*sh.box())), sh.xform())
    ed = fc.Editor(s)
    with ThreadPoolExecutor(2) as pool:
        reads = [ed.measurement_inputs()]
        for rev in range(6):
            job = pool.submit(ed.commit, rev, {body: sh.xform((rev + 1, 0, 0))})
            reads.append(ed.measurement_inputs())
            assert job.result()["status"] == "ACCEPTED"
            reads.append(ed.measurement_inputs())
    for snapshot in reads:
        assert snapshot.scene.transform(body)[0, 3] == snapshot.revision
        assert snapshot.epoch == ed.epoch


def test_slab_with_opening_allowed_but_conflicting_rule_refused():
    s = _scene()
    floor = sh.plate_with_holes(-2, 2, -2, 2, -0.25, 0, holes=[(-1, 0, -1, 0)])
    i = s.add_instance(s.add_mesh(fc.Mesh(*floor)), sh.xform(), fab.STRUCT)
    j = s.add_instance(s.add_mesh(fc.Mesh(*sh.box())), sh.xform((1, 1, 0.5)), fab.PRECISION, 0.1)
    keys = {"slab": i, "tool": j}
    ok, pairs = bind_supports(s, keys, [("tool", "slab")], slab_keys={"slab"})
    assert pairs == ((j, i),) and ok.rule_for(i, j) == (0., ALLOW)
    s.set_rule(fab.PRECISION, fab.STRUCT, 0.025)
    with pytest.raises(ValueError, match="conflicts"):
        bind_supports(s, keys, [("tool", "slab")], slab_keys={"slab"})


def test_neighbouring_slab_authorisation_keeps_the_wall_margin_on_plant_l():
    model = fab.make_fab(**fab.SIZES["L"])
    machine, original, neighbour, wall = 13677, 261, 260, 4022
    assert model.tag[original] == model.tag[neighbour] == "slab"
    assert model.tag[wall] == "wall_spine"
    raw = model.build().fork(protect_margins=True)
    bound, supports = bind_supports(
        raw, {"tool": machine, "start": original, "adjacent": neighbour},
        [("tool", "start"), ("tool", "adjacent")], slab_keys={"start", "adjacent"},
    )
    assert supports == ((machine, original), (machine, neighbour))
    # One static target. The permission is defined before testing the placement.
    target = raw.transform(machine)
    target[1, 3] -= 0.870
    for s, want in [(raw, {neighbour: 0.980, wall: 0.855}), (bound, {wall: 0.855})]:
        s.check_all()
        assert s.num_clashes == 0
        s.move(np.array([machine], np.uint32), target[None])
        s.check_all()
        rows = fc.clash_table(s)
        assert all(r["b"] == machine and r["status"] == "clearance" and r["required"] == 1.0 for r in rows)
        assert {r["a"]: r["distance"] for r in rows} == pytest.approx(want)

    # Applying a blanket class check would invalidate all 57 intended slab contacts.
    changed = model.copy()
    changed.rules = [(a, b, 1., fc.Policy.CHECK, zone) if (a, b) == (fab.STRUCT, fab.PRECISION)
                     else (a, b, gap, policy, zone) for a, b, gap, policy, zone in model.rules]
    removed = set(model.intended_contacts()) - set(changed.intended_contacts())
    assert len(removed) == 57
    checked = changed.build().fork(protect_margins=True)
    checked.check_all()
    assert {(r["a"], r["b"], r["status"]) for r in fc.clash_table(checked)} == {
        (a, b, "contact") for a, b in removed
    }
