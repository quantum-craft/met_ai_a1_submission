"""Input semantics stay the same when a different factory supplies the data."""
import json
from pathlib import Path

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes
from fabclash.plant_io import load_plant, parse_plant


WORKSHOP = Path(__file__).resolve().parents[1] / "examples" / "plants" / "workshop.json"


def test_workshop_strict_assets_layout_measure_and_sweep():
    p = load_plant(WORKSHOP)
    assert p.name == "Workshop"
    assert p.ids == {"C-01": 0, "P-01": 1, "T-02": 2, "Z-02": 3}
    assert p.movable == frozenset({1, 2})
    assert p.editor.owner(3) == 2
    assert p.model.mesh[1] == p.model.mesh[3]
    snapshot = fc.measurement_snapshot(p.editor, model=p.model)
    row, = fc.plant_details(snapshot)["rows"]
    assert (row["name_a"], row["name_b"]) == ("C-01", "P-01")
    assert row["overlap_m3"] == pytest.approx(.1) and row["point_kind"] == "interior"
    goal = {1: shapes.xform((2.9, 0, 0))}
    assert p.editor.preview(0, goal)["status"] == "BLOCKED"
    assert p.editor.commit_layout(0, goal)["status"] == "ACCEPTED"
    current = fc.measurement_snapshot(p.editor, model=p.model)
    assert not fc.plant_details(current)["rows"]
    measured = fc.measure_clearance(current, 0, 1)
    assert measured["required_m"] == .025
    assert measured["surface_gap_m"] == pytest.approx(1.9)
    assert p.editor.preview(1, {1: shapes.xform((-2, 0, 0))})["status"] == "BLOCKED"
    assert p.editor.commit(1, {2: shapes.xform((8, 0, 6))})["status"] == "ACCEPTED"
    np.testing.assert_allclose(p.editor.transform(3)[:3, 3], (8, 1.5, 6))


def _scene():
    return dict(
        name="工場", units="m", meshes={"asset": {"box": [1, 1, 1]}},
        objects=[dict(id="甲", mesh="asset", role="structure", position=[0, 0, 0]),
                 dict(id="乙", mesh="asset", role="structure", position=[1, 0, 0])],
    )


def test_rules_are_data_not_generated_fab_defaults():
    data = _scene()
    p = parse_plant(data)
    assert not p.movable and p.model.tag == ["甲", "乙"]
    assert p.model.cls == [fab.STRUCT, fab.STRUCT]
    # Default synthetic policy ignores structure/structure. Here touching counts.
    assert fc.clash_table(p.editor)[0]["status"] == "contact"
    data["rules"] = [dict(a="structure", b="structure", policy="allow_contact")]
    assert not len(parse_plant(data).editor.clashes()["a"])
    data["objects"][0].update(clearance=.03, tolerance=.004)
    data["objects"][1].update(tolerance=.006)
    scene = parse_plant(data).editor.snapshot()
    assert scene.rule_for(0, 1) == (pytest.approx(.04), fc.Policy.CHECK)
    data["rules"][0]["policy"] = "ignore"
    assert parse_plant(data).editor.snapshot().rule_for(0, 1) is None


def test_zones_differ_from_storeys_and_never_exempt_solid_intersection():
    data = _scene()
    a, b = data["objects"]
    a.update(floor=1, zone=100)
    b.update(floor=2, zone=100, position=[1.1, 0, 0])
    data["rules"] = [dict(a="structure", b="structure", clearance=.2,
                          policy="check", same_zone_only=True)]
    assert fc.clash_table(parse_plant(data).editor)[0]["status"] == "clearance"
    b["zone"] = 200
    assert not len(parse_plant(data).editor.clashes()["a"])
    b["position"] = [.9, 0, 0]
    assert fc.clash_table(parse_plant(data).editor)[0]["status"] == "hard"


def test_interleaved_assemblies_and_rigid_pose_do_not_depend_on_role_or_name():
    data = _scene()
    matrix = shapes.xform((2, 3, 4), (0., .4, -.2))
    data["objects"] = [
        dict(id="x", mesh="asset", role="misc", movable=True, group="unit", transform=matrix.tolist()),
        dict(id="y", mesh="asset", role="tool", position=[0, 0, 0]),
        dict(id="z", mesh="asset", role="pipe", movable=True, group="unit", position=[2, 4, 4]),
    ]
    p = parse_plant(data)
    assert p.editor.owner(2) == 0 and p.movable == frozenset({0})
    data["objects"][0]["transform"][0][3] = 9
    np.testing.assert_allclose(p.editor.transform(0), matrix, atol=1e-15)
    np.testing.assert_array_equal(p.model.xf[0], p.editor.transform(0))
    assert p.editor.snapshot().rule_for(0, 2) is None


@pytest.mark.parametrize("invalid", [
    {"mesh": "missing"}, {"id": "乙"}, {"group": ""}, {"role": "typo"},
    {"clearnce": 1}, {"clearance": -1}, {"tolerance": True}, {"zone": -1},
    {"zone": 2**32}, {"position": [0, 0, float("inf")]}, {"movable": "false"},
    {"position": [0, 0]}, {"transform": np.eye(4).tolist()},
])
def test_reject_ambiguous_object(invalid):
    data = _scene()
    data["objects"][0].update(invalid)
    with pytest.raises(ValueError, match=r"objects\[[01]\]"):
        parse_plant(data)


def test_reject_non_rigid_assembly_conflicts_and_duplicate_rules():
    data = _scene()
    a, b = data["objects"]
    del a["position"]
    for scale in (1.1, -1):
        a["transform"] = np.diag([scale, 1, 1, 1]).tolist()
        with pytest.raises(ValueError):
            parse_plant(data)
    a.update(transform=np.eye(4).tolist(), group="rig", movable=True)
    b.update(group="rig")
    with pytest.raises(ValueError, match="agree"):
        parse_plant(data)
    b.update(movable=True)
    data["rules"] = [dict(a="structure", b="tool", policy="check"),
                     dict(a="tool", b="structure", policy="ignore")]
    with pytest.raises(ValueError, match="duplicate"):
        parse_plant(data)


def test_mesh_indices_and_geometry_must_pass_before_editing():
    data = _scene()
    vertices, faces = shapes.box()
    def check(v, t):
        data["meshes"]["asset"] = dict(vertices=v, triangles=t)
        with pytest.raises(ValueError):
            parse_plant(data)
    check(vertices.tolist(), faces[:-1].tolist())
    check(vertices.tolist(), faces[:, ::-1].tolist())
    for bad in (-1, 1.5, True, len(vertices), 2**32):
        invalid = faces.tolist()
        invalid[0][0] = bad
        check(vertices.tolist(), invalid)
    v, f = shapes.merge([shapes.box(), shapes.box(center=(2, 0, 0))])
    check(v.tolist(), f.tolist())


def test_reject_duplicate_field_and_units(tmp_path):
    path = tmp_path / "plant.json"
    path.write_text('{"units":"mm","units":"m"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON"):
        load_plant(path)
    data = _scene()
    data["units"] = "mm"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="units"):
        load_plant(path)


def test_save_copy_uses_only_committed_poses_and_preserves_mixed_groups(tmp_path):
    src = tmp_path / "input.json"
    src.write_bytes(WORKSHOP.read_bytes())
    p = load_plant(src)
    src.write_bytes(b"changed by another application")
    goal = {1: shapes.xform((2.9, 0, 0))}
    assert p.editor.commit_layout(0, goal)["status"] == "ACCEPTED"
    turned = shapes.xform((8, 0, 6), (0, 0, .7))
    assert p.editor.commit(1, {2: turned})["status"] == "ACCEPTED"
    assert p.editor.preview(2, {1: shapes.xform((3.2, 0, 0))})["status"] == "CLEAR"
    with pytest.raises(ValueError, match="json"):
        p.save_copy(tmp_path / "scene.txt")
    with pytest.raises(FileExistsError):
        p.save_copy(src)
    assert src.read_bytes() == b"changed by another application"
    path = tmp_path / "修正.json"
    assert p.save_copy(path) == path
    q = load_plant(path)
    assert q.editor.revision == 0 and p.editor.revision == 2
    assert q.model.tag == p.model.tag and q.ids == p.ids and q.movable == p.movable
    assert q.model.rules == p.model.rules and q.editor.owner(3) == 2
    assert not len(q.editor.clashes()["a"])
    for i in q.ids.values():
        np.testing.assert_allclose(q.editor.transform(i), p.editor.transform(i), atol=1e-14)
    assert set(tmp_path.iterdir()) == {src, path}


def test_save_does_not_silently_drop_rule_changes_or_expose_partial_files(tmp_path, monkeypatch):
    data = _scene()
    p = parse_plant(data)
    dst = tmp_path / "snapshot.json"
    def fail(data, stream, **kwargs):
        stream.write('{"objects":[')
        raise OSError("out of space")
    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", fail)
        with pytest.raises(OSError, match="out of space"):
            p.save_copy(dst)
    assert not list(tmp_path.iterdir())
    p.editor.set_rule(0, fab.STRUCT, fab.STRUCT, .1)
    with pytest.raises(ValueError, match="rules"):
        p.save_copy(dst)
    assert not dst.exists()

def test_fixed_even_in_mixed_transaction():
    p = load_plant(WORKSHOP)
    start = p.editor.transform(1)
    goals = {1: shapes.xform((3, 0, 0)), 0: shapes.xform((-3, 0, 0))}
    for method in (p.editor.preview, p.editor.commit_layout, p.editor.commit):
        with pytest.raises(ValueError, match="fixed"):
            method(0, goals)
    assert p.editor.revision == 0
    np.testing.assert_array_equal(start, p.editor.transform(1))
    with pytest.raises(ValueError, match="live roots"):
        fc.Editor(p.model.build(), movable_roots=[3])
    design = {i: p.editor.transform(i) for i in (2, 3)}
    design[2][0, 3] += 1
    fixed = fc.Editor(p.model.build(), movable_roots=[], assembly_designs={2: design})
    with pytest.raises(ValueError, match="fixed"):
        fixed.restore_assembly(0, 2, commit=True)
    assert fixed.revision == 0


def test_policy_count_and_geometric_measure_are_distinct():
    data = json.loads(WORKSHOP.read_text(encoding="utf8"))
    data["objects"] = data["objects"][:2]
    data["objects"][1].update(position=[.99951, 0, 0], clearance=0)
    data["rules"] = [dict(a="structure", b="precision", policy="allow_contact")]
    p = parse_plant(data)
    sn = fc.measurement_snapshot(p.editor, model=p.model)
    assert not fc.plant_details(sn)["rows"]
    assert fc.measure_interference(sn, 0, 1)["overlap_m3"] == pytest.approx(.00049)


@pytest.mark.parametrize("offset", (500_000., -2_712_000.))
def test_survey_coordinates_warn_but_do_not_shift_or_rewrite(tmp_path, caplog, offset):
    data = _scene()
    for o in data["objects"]:
        o["position"][1] += offset
    matrix = np.eye(4)
    matrix[:3, 3] = data["objects"][1].pop("position")
    data["objects"][1]["transform"] = matrix.tolist()
    p = parse_plant(data)
    assert "site origin" in p.precision_warning and p.precision_warning in caplog.text
    saved = load_plant(p.save_copy(tmp_path / "copy.json"))
    for i in range(2):
        assert saved.editor.transform(i)[1, 3] == offset
    assert not parse_plant(_scene()).precision_warning


def test_precision_warning_checks_transformed_extent_and_local_vertices():
    data = _scene()
    v, t = shapes.box()
    v[:, 0] += 250_100.
    data["meshes"]["asset"] = dict(vertices=v.tolist(), triangles=t.tolist())
    data["objects"][0]["position"][0] = 250_000.
    assert parse_plant(data).precision_warning
    v[:, 0] += 300_000.
    data["meshes"]["asset"]["vertices"] = v.tolist()
    for o in data["objects"]:
        o["position"][0] = -550_100.
    assert parse_plant(data).precision_warning


@pytest.mark.parametrize("used", (False, True))
def test_diagnostics_name_the_defective_asset(used):
    data = _scene()
    v, t = shapes.box()
    data["meshes"]["damaged panel"] = dict(vertices=v.tolist(), triangles=t[:-1].tolist())
    if used:
        data["objects"][0]["mesh"] = "damaged panel"
    with pytest.raises(ValueError, match="damaged panel.*open_edges=3"):
        parse_plant(data)


def test_floor_contact_and_column_clearance_are_distinct():
    plant = load_plant(WORKSHOP.with_name("supported.json"))
    sn = fc.measurement_snapshot(plant.editor)
    column, sensor = plant.ids["Pillar"], plant.ids["Sensor"]
    for i in (column, sensor):
        contact = fc.measure_interference(sn, i, plant.ids["Deck"])
        assert contact["geometry"] == "contact" and contact["verdict"] == "CLEAR"
    for scope in ("all", "equipment_structure"):
        row, = fc.plant_details(sn, scope=scope)["rows"]
        assert {row["a"], row["b"]} == {column, sensor}
        assert row["surface_gap_m"] == pytest.approx(.020)
        assert row["shortfall_m"] == pytest.approx(.005)
