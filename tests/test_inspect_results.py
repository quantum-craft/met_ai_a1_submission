"""Check ordering and bounds independently of any one plant's IDs."""
from pathlib import Path
import sys

import pytest

import fabclash as fc
from fabclash import shapes
from fabclash.fab import STRUCT, TOOL, ACCESS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/interview"))
from inspect_results import Results, empty_reason, status
import presentation as p


def test_inspect_path_uses_sorted_matches_across_pages_and_rejects_new_revision():
    count = 1001
    class Model:
        tag = ["wall"] + ["Line-A" if i % 5 else "Line-B" for i in range(count)]
        cls = [STRUCT] * (count + 1)

        def __len__(self):
            return len(self.tag)

    model = Model()
    # Names repeat and IDs are not the ordering key.
    rows = [dict(a=0, b=i+1, revision=4, complete=True, shortfall_m=(73*i % count) / 100)
            for i in range(count)]
    path = Results(rows, model, "Short", "LINE-A")
    assert len(path.indices) == 800
    assert all(rows[i]["shortfall_m"] >= rows[j]["shortfall_m"]
               for i, j in zip(path.indices, path.indices[1:]))
    for pos, i in enumerate(path.indices):
        assert path.position(rows[i]) == pos
        assert path.position(dict(rows[i], revision=5)) is None
        assert path.at(pos) == (i, pos//20+1)
        assert path.page(pos//20+1).items[pos%20] == i
    assert path.at(-1) is path.at(800) is None
    assert Results(rows, model, "All", "missing").indices == ()
    assert Results(rows, model, "All", "#904").indices == (903,)
    assert Results(rows, model, "All", "", 2).at(820)[1] == 42


def test_volume_bounds_keep_measured_gap_and_policy_separate():
    r = dict(a=1, b=2, complete=True, verdict="BLOCKED", volume_issue="subresolution_overlap",
             volume_upper_m3=1.47e-15, surface_gap_m=.0002, pa_m=(0., 0., 0.), pb_m=(0., .0002, 0.),
             point_kind="nearest", overlap_m3=None)
    rows = [r, dict(a=2, b=3, overlap_m3=.5)]
    assert Results(rows, None, "Bounds").indices == (0,)
    assert Results(rows, None, "All", order=1).indices == (1, 0)
    card = p.evidence_card(r)
    assert card["status"] == "BLOCKED" and "0.200 mm" in card["metric"]
    assert "resolution" in card["note"] and "1.47e-15" in card["note"]
    report = dict(rows=[r], complete=True, pending_count=0)
    assert status(report) == "BLOCKED"
    assert status(dict(report, rows=[])) == "CLEAR"
    assert status(dict(report, pending_count=1)) == "REVIEW"
    assert status(dict(report, complete=False, rows=[])) == "REVIEW"


@pytest.mark.parametrize("roles, scope, reason", [
    ((), "all", "at least two objects"),
    ((TOOL,), "all", "at least two objects"),
    ((TOOL, TOOL), "equipment_structure", "No building components"),
    ((STRUCT, STRUCT), "equipment_structure", "No equipment"),
    ((ACCESS,), "equipment_structure", "No equipment or building components"),
    ((TOOL, STRUCT), "equipment_structure", None),
    ((STRUCT, TOOL), "all", None),
])
def test_empty_scope_differs_from_distant_objects(roles, scope, reason):
    scene = fc.Scene()
    mid = scene.add_mesh(fc.Mesh(*shapes.box()))
    for i, role in enumerate(roles):
        scene.add_instance(mid, shapes.xform((100. * i, 0., 0.)), role)
    report = fc.plant_details(fc.measurement_snapshot(scene), scope=scope)
    assert report["complete"] and not report["rows"] and report["candidates"] == 0
    if reason:
        assert report["possible_pairs"] == 0
        assert status(report) == "NO_CANDIDATES"
        assert reason in empty_reason(report)
    else:
        assert report["possible_pairs"] == 1
        assert status(report) == "CLEAR"


def test_asset_review_takes_priority_over_empty_scope():
    scene = fc.Scene()
    vertices, triangles = shapes.box()
    mid = scene.add_mesh(fc.Mesh(vertices, triangles[:-1]))
    scene.add_instance(mid, shapes.xform(), STRUCT)
    report = fc.plant_details(fc.measurement_snapshot(scene, strict=False), scope="equipment_structure")
    assert report["asset_issues"] and not report["possible_pairs"]
    assert status(report) == "REVIEW"


def test_confirmed_violation_remains_blocked_while_measurements_are_pending():
    from inspect_results import confirmed_count

    waiting = dict(policy_verdict="REVIEW", complete=False)
    blocked = dict(policy_verdict="BLOCKED", complete=False)
    report = dict(rows=[waiting, blocked], pending_count=2, complete=False)
    assert status(report) == "BLOCKED" and confirmed_count(report) == 1
    assert status(dict(report, rows=[waiting])) == "REVIEW"


def test_unverified_nearest_points_display_only_guarded_distance_range():
    r = dict(a=1, b=3, complete=False, reason="off_surface_witness",
             pa_m=(1., 0., 0.), pb_m=(2., 0., 0.),
             lower_m=.002392980892, upper_m=.002392980963)
    card = p.evidence_card(r)
    assert card["status"] == "REVIEW" and card["location"] == ()
    assert card["metric"] == "Bounds only"
    assert card["note"] == "2.392980 to 2.392981 mm"
