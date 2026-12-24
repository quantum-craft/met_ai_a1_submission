"""Background state on an in-memory OpenUSD stage. No Kit window or renderer."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
INTERVIEW = ROOT / "examples" / "interview"


def test_draft_picks_preserve_sides_and_ignore_partial_input(monkeypatch):
    monkeypatch.syspath_prepend(str(INTERVIEW))
    from ghost import draft_picks
    assert draft_picks({"a": None, "b": 0}, 5) == {0: "b"}
    assert draft_picks((3, 3), 5) == {3: "a"}
    assert draft_picks((np.int64(2), 0), 5) == {2: "a", 0: "b"}
    assert draft_picks((-1, 5), 5) == draft_picks((True, 2.5), 5) == {}


@pytest.fixture
def scene(monkeypatch):
    Usd = pytest.importorskip("pxr.Usd")
    monkeypatch.syspath_prepend(str(INTERVIEW))
    from controller import Demo
    # Only the separate Overlay class needs Kit's UI.
    ui = SimpleNamespace(scene=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(ui=ui))
    monkeypatch.setitem(sys.modules, "omni.ui", ui)
    monkeypatch.setitem(sys.modules, "omni.ui.scene", ui.scene)
    spec = spec_from_file_location("usd_view_test", INTERVIEW / "usd_view.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = Demo(plant=ROOT / "examples" / "plants" / "workshop.json")
    view = module.PlantView(Usd.Stage.CreateInMemory())
    view.load(demo.scenario)
    return view, demo


def opacity(view, name):
    from pxr import UsdShade
    shader = UsdShade.Shader.Get(view.stage, f"/World/Looks/{name}/Shader")
    return shader.GetInput("opacity").Get()


def visible(view, path):
    from pxr import UsdGeom
    return UsdGeom.Imageable(view.stage.GetPrimAtPath("/World/" + path)).ComputeVisibility() == "inherited"


def test_pair_evidence_and_other_session_layers_survive_mode_switches(scene):
    from inspection import Inspector, selected
    from pxr import Sdf
    view, demo = scene
    session = view.stage.GetSessionLayer()
    other = Sdf.Layer.CreateAnonymous("other.usda")
    session.subLayerPaths.append(other.identifier)
    inspector = Inspector(demo)
    poses, row = selected(inspector.snapshot, inspector.measure_pair(0, 1))
    view.inspection(poses, row)
    op = view._ops["pair", 0]
    inst = view._instancer
    root = view.stage.GetRootLayer().ExportToString()
    for fraction in (.04, .08, .12, 0.):
        view.set_background("ghost", fraction)
        assert len(session.subLayerPaths) == 2
        assert opacity(view, "structure") == pytest.approx(fraction)
        assert opacity(view, "pair_a") == pytest.approx(.18)
        assert opacity(view, "pair_b") == pytest.approx(.30)
        assert opacity(view, "intersection") is None
        assert view.foreground_ids == {0, 1}
        assert view.visible_body(2) == (fraction > 0.)
        assert not view.visible_body(2, include_background=False)
        assert view.visible_body(0, include_background=False)
        assert view._ops["pair", 0] is op and view._instancer is inst
        assert view.stage.GetPrimAtPath("/World/Inspection/Intersection")
    view.set_background("isolate")
    assert not visible(view, "Plant")
    assert list(session.subLayerPaths) == [other.identifier]
    view.set_background("context")
    assert view.stage.GetRootLayer().ExportToString() == root
    assert demo.revision == 0
    view.set_background("ghost")
    view.inspection(poses, row, only=True)
    assert not view.foreground_ids and not any(view.visible_body(i) for i in range(4))
    view.inspection(poses, row)
    assert view.background_mode == "ghost" and view.foreground_ids == {0, 1}
    view.clear_background()
    assert list(session.subLayerPaths) == [other.identifier]


def test_ghost_reveal_survives_pair_display_toggles(scene):
    from inspection import Inspector, selected
    view, demo = scene
    inspector = Inspector(demo)
    poses, row = selected(inspector.snapshot, inspector.measure_pair(0, 1))
    eye = (3., -5., 8.)
    view.inspection(poses, row)
    view.cut_above(9.)
    view.set_background("ghost", .12)
    assert view.visible_body(2) and not view.visible_body(3)
    view.reveal_pair(eye, poses)
    cut, hidden = view.reveal
    before = (cut, hidden.copy())
    assert 2 in hidden and not view.visible_body(2)

    for show, only in ((False, False), (True, False), (True, True), (True, False)):
        view.inspection(poses, row, show=show, only=only)
        # The UI temporarily requests isolation for Overlap only.
        view.set_background("isolate" if only else "ghost", .12)
        assert view.reveal == before and not view.visible_body(2)
        assert view.cut_height == 9. and demo.revision == 0
        assert bool(view.stage.GetPrimAtPath("/World/Inspection/Intersection")) == show
        if only:
            assert not visible(view, "Plant") and not view.foreground_ids
        else:
            assert view.background_mode == "ghost" and view.foreground_ids == {0, 1}
            assert opacity(view, "structure") == pytest.approx(.12)
    view.reveal_pair(eye, poses)
    assert view.reveal is None and view.visible_body(2) and not view.visible_body(3)


@pytest.mark.parametrize("change", ["pair", "revision", "pose", "context", "isolate", "back", "reload"])
def test_ghost_reveal_belongs_to_one_pair_view(scene, change):
    from inspection import Inspector, selected
    view, demo = scene
    inspector = Inspector(demo)
    poses, row = selected(inspector.snapshot, inspector.measure_pair(0, 1))
    view.inspection(poses, row)
    view.set_background("ghost")
    view.reveal_pair((3., -5., 8.), poses)
    assert view.reveal and not view.visible_body(2)
    if change == "pair":
        view.inspection(*selected(inspector.snapshot, inspector.measure_pair(1, 0)))
    elif change == "revision":
        view.inspection(poses, dict(row, revision=row["revision"] + 1), show=False)
    elif change == "pose":
        poses[1][0, 3] += .25
        view.inspection(poses, row, show=False)
    elif change == "back":
        view.clear_inspection()
    elif change == "reload":
        view.load(demo.scenario)
    else:
        view.set_background(change)
    view.set_background("ghost")
    assert view.reveal is None and view.visible_body(2)


def test_draft_picks_locator_cut_and_reload(scene):
    view, demo = scene
    picks = {"a": 1, "b": 2}
    view.cut_above(4.)
    view.set_background("ghost", picks=picks)
    assert view.foreground_ids == {1} and not view.visible_body(2)
    assert not view.visible_body(3) and not visible(view, "draft/o2")
    view.cut_above(None)
    assert view.foreground_ids == {1, 2} and not view.visible_body(3)
    assert {1, 2}.issubset(view._instancer.GetInvisibleIdsAttr().Get())
    view.locate(1, aspect=.64, fov_ratio=1.)
    view.set_background("isolate", picks=picks)
    assert visible(view, "locator/o1") and not visible(view, "draft/o1")
    assert visible(view, "draft/o2") and not view.visible_body(0)
    view.clear_locator()
    assert visible(view, "draft/o1")
    view.set_background("ghost", picks=(None, 3))
    assert not view.visible_body(3)
    view.show_volumes(True)
    assert view.foreground_ids == {3} and visible(view, "draft/o3")
    view.load(demo.scenario)
    assert view.background_mode == "context" and not view.foreground_ids
    assert not view.stage.GetPrimAtPath("/World/draft")
    assert not list(view.stage.GetSessionLayer().subLayerPaths)


def test_copies_and_zone_outline_stay_distinct(scene):
    view, demo = scene
    demo.select_object(1)
    view.reselect(demo.scenario)
    view.alternative({2: demo.pose(2)})
    view.highlight({i: demo.pose(i) for i in (0, 3)})
    view.set_background("ghost")
    assert visible(view, "pair/o3/Outline") and opacity(view, "outline") is None
    for name, i in (("committed", 1), ("alternative", 2)):
        assert visible(view, f"{name}/o{i}") and view.visible_body(i)
        assert opacity(view, name) == pytest.approx(.08)
    view.set_background("isolate")
    assert not any(view.visible_body(i) for i in (1, 2))
    view.set_background("ghost")
    view.reselect(demo.scenario)
    assert opacity(view, "committed") is None and not view.foreground_ids


def test_failed_material_update_removes_only_our_overrides(scene, monkeypatch):
    from pxr import Sdf
    view, _ = scene
    session = view.stage.GetSessionLayer()
    other = Sdf.Layer.CreateAnonymous("camera.usda")
    session.subLayerPaths.append(other.identifier)
    camera = Sdf.CreatePrimInLayer(session, "/Cameras/Current")
    camera.typeName = "Camera"
    before = session.ExportToString()
    view.set_background("ghost", picks=(1,))

    def fail(*args):
        raise RuntimeError("material update failed")

    monkeypatch.setattr(view._ghost, "set", fail)
    with pytest.raises(RuntimeError, match="material update"):
        view.set_background("ghost", .2, picks=(1,))
    assert session.ExportToString() == before
    assert view.background_mode == "context" and not view.foreground_ids
    assert view.visible_body(1) and not view.stage.GetPrimAtPath("/World/draft")
