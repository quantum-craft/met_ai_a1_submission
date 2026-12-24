"""World geometry and Kit gesture contracts, without a Kit session or mouse automation."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
INTERVIEW = ROOT / "examples" / "interview"


@pytest.fixture
def picking(monkeypatch):
    monkeypatch.syspath_prepend(str(INTERVIEW))
    import picking
    return picking


def test_segment_two_sided_shared_edge_and_miss(picking):
    vertices = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
    faces = np.array([[0, 1, 2], [3, 1, 2], [0, 0, 0]])
    eye = [.5, .5, 2]
    hit = picking.first_hit
    assert hit(eye, [0, 0, -4], vertices, faces) == .25
    assert hit(eye, [0, 0, -4], vertices, faces, limit=.24) is None
    assert hit(eye, [0, 0, -1], vertices, faces, limit=1.) == 1.
    assert hit([.3, .8, 0], [0, 0, 1], vertices, faces) == 1.
    assert hit([1, 1, 0], [-1, 0, 1], vertices, faces) == 1.
    for direction in ([0, 0, 1], [1, 0, 0], [0, 0, 0], [-2, 0, -1]):
        assert hit(eye, direction, vertices, faces) is None
    assert hit(eye, [0, 0, -1], vertices, faces[-1:]) is None


@pytest.fixture
def plant(picking):
    import controller
    demo = controller.Demo(plant=ROOT / "examples/plants/workshop.json", keep_geometry=True)
    model = demo.scenario.model
    boxes = np.array([model.world_box(i) for i in range(len(model))])
    view = NS(model=model, _committed=np.array([demo.pose(i) for i in range(len(model))]),
              _box_lo=boxes[:, 0], _box_hi=boxes[:, 1], _hidden=set(), _visible_copies=set(),
              _ghost=NS(opacity=None), _volumes=True, cut_height=None,
              background_mode="context", foreground_ids=frozenset())
    view.visible_body = lambda i: i not in view._hidden or i in view._visible_copies
    return view


def test_real_plant_front_back_hidden_and_group_child(plant, picking):
    pick = picking.pick_bodies
    assert pick(plant, [3, 0, 0], [-1, 0, 0]) == [1, 0]
    assert pick(plant, [3, 0, 0], [-1, 0, 0], limit=2.) == [1]
    assert pick(plant, [7.1, 2.5, 6.1], [0, -1, 0]) == [3, 2]
    assert pick(plant, [7.8, .8, 8], [0, 0, -1]) == []  # inside the box, outside the tetrahedron
    plant._hidden = {0, 1}
    assert pick(plant, [3, 0, 0], [-1, 0, 0]) == []
    plant._visible_copies.add(0)
    assert pick(plant, [3, 0, 0], [-1, 0, 0]) == [0]


def test_rotated_shared_asset_and_coincident_instances(picking):
    # Rotate a right triangle 90 degrees around Y, then stack copies along X.
    model = NS(mesh=[0] * 3, mesh_names=["one"],
               geometry={"one": ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])})
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    poses[:, :3, 3] = [[0, 3, 2], [4, 3, 2], [4, 3, 2]]
    view = NS(_committed=poses, model=model, visible_body=lambda i: True,
              _box_lo=poses[:, :3, 3] - [0, 0, 1], _box_hi=poses[:, :3, 3] + [0, 1, 0])
    assert picking.pick_bodies(view, [8, 3.2, 1.9], [-1, 0, 0]) == [1, 2, 0]
    assert picking.pick_bodies(view, [8, 3.9, 1.1], [-1, 0, 0]) == []


class Widget:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def clear(self):
        self.cleared = True


@pytest.fixture
def viewport_pick(monkeypatch, picking):
    scene = NS(Screen=Widget, Transform=Widget, GestureManager=Widget, DragGesture=Widget, ClickGesture=Widget,
               GestureState=NS(ENDED="ended", CANCELED="canceled"))
    ui = NS(scene=scene)
    monkeypatch.setitem(sys.modules, "omni", NS(ui=ui))
    monkeypatch.setitem(sys.modules, "omni.ui", ui)
    monkeypatch.setitem(sys.modules, "omni.ui.scene", scene)
    spec = spec_from_file_location("viewport_pick_under_test", INTERVIEW / "viewport_pick.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unprojection_perspective_and_orthographic(viewport_pick):
    # Right-handed camera at (4, 2, 1), near = 1, far = 5.
    view = np.eye(4)
    view[3, :3] = [-4, -2, -1]
    projection = np.array([[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, -1.5, -1.], [0, 0, -2.5, 0]])
    near, direction, limit = viewport_pick._ray((.5, .25), np.linalg.inv(view @ projection))
    np.testing.assert_allclose(near, [4.5, 2.25, 0], atol=1e-12)
    np.testing.assert_allclose(direction * limit, [2., 1., -4.])
    near, direction, limit = viewport_pick._ray((.5, .25), np.linalg.inv(view))
    np.testing.assert_allclose(near, [4.5, 2.25, 0])
    np.testing.assert_allclose(direction * limit, [0., 0., 2.])
    projection[2, 2], projection[3, 2] = -1., -2.
    _, direction, limit = viewport_pick._ray((.5, .25), np.linalg.inv(view @ projection))
    assert limit == np.inf
    np.testing.assert_allclose(direction, [.5, .25, -1.])


def test_mouse_up_only_current_short_unmodified_click(plant, viewport_pick):
    vp = NS(resolution=(1000, 800), camera_path="perspective", ndc_to_world=np.eye(4))
    vp.ndc_to_world[2, 2] = 3
    vp.map_ndc_to_texture = lambda mouse: (None, vp if abs(mouse[0]) < .9 else None)
    canvas = NS(scene=Widget(), computed_width=1000, computed_height=800)
    app = NS(view=plant, viewport=vp, overlay=NS(_view=canvas), mode="Measure",
             demo=NS(epoch=1, revision=0), inputs=NS(busy=False, dirty=False))
    results = []
    picker = viewport_pick.Picker(app, results.append)
    drag, gesture = picker._screen.gesture
    gesture.state = "ended"
    assert not picker.enabled and gesture.mouse_button == 0 and gesture.modifiers == 0
    shape = NS(gesture_payload=NS(mouse=(0., 0.)))
    picker.enabled = True
    drag.on_began_fn(shape)
    assert not results
    gesture.on_ended_fn(shape)
    assert results == [[0]] and picker.current
    plant.cut_height = 1.
    assert not picker.current
    shape.gesture_payload.mouse = (.85, .85)
    drag.on_began_fn(shape)
    gesture.on_ended_fn(shape)
    assert results == [[0], []]
    results.clear()
    shape.gesture_payload.mouse = (0., 0.)
    drag.on_began_fn(shape)
    shape.gesture_payload.mouse = (.1, 0.)
    drag.on_changed_fn(shape)
    shape.gesture_payload.mouse = (0., 0.)
    gesture.on_ended_fn(shape)
    for obj, attr, new in ((vp, "resolution", (500, 500)), (vp, "ndc_to_world", np.eye(4)),
                           (plant._ghost, "opacity", .1), (app.demo, "epoch", 2),
                           (app.demo, "revision", 1), (picker, "enabled", True)):
        drag.on_began_fn(shape)
        setattr(obj, attr, new)
        gesture.on_ended_fn(shape)
    for obj, attr, new in ((shape.gesture_payload, "mouse", (.95, 0.)),
                           (app.inputs, "busy", True), (app.inputs, "dirty", True),
                           (gesture, "state", "canceled"), (gesture.manager, "modifiers", 1)):
        original = getattr(obj, attr)
        setattr(obj, attr, new)
        drag.on_began_fn(shape)
        gesture.on_ended_fn(shape)
        setattr(obj, attr, original)
    assert not results
    picker.close()
    assert not picker.enabled and picker._layer.cleared
