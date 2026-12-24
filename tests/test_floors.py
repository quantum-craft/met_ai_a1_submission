"""Camera floor selection depends on metadata and committed bounds, never on IDs."""
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from fabclash import fab

INTERVIEW = Path(__file__).resolve().parents[1] / "examples" / "interview"
sys.path.insert(0, str(INTERVIEW))
from floors import catalogue, floor_label, manual_height, slider_height  # noqa: E402


def boxes(bottoms, tops):
    lo = np.zeros((len(bottoms), 3))
    hi = np.ones_like(lo)
    lo[:, 2], hi[:, 2] = bottoms, tops
    return lo, hi


def test_generated_storeys_exclude_roof_and_unassigned():
    m = fab.make_fab(**fab.SIZES["S"])
    n = m.meta["floors"]
    lo, hi = np.array([m.world_box(i) for i in range(len(m))]).transpose(1, 0, 2)
    floors = catalogue(m, lo, hi)
    assert [x.index for x in floors.levels] == list(range(n))
    assert [x.name for x in floors.levels] == [f"Level {i + 1}" for i in range(n)]
    assert floor_label(m, n) == "Roof"
    assert floor_label(m, -1) == floor_label(m, None) == "Unassigned"
    for f in floors.levels:
        assert f.ids == tuple(i for i, tag in enumerate(m.floor) if tag == f.index)
        assert f.index * fab.H < f.cut <= (f.index + 1) * fab.H - fab.SLAB_T
    assert floors.levels[-1].cut == pytest.approx(lo[np.asarray(m.floor) == n, 2].min())


def test_sparse_external_labels_sort_by_height_and_keep_cross_storey_members():
    # A tall unlabelled riser intersects all three floors. No storey is invented
    # from its extent, and it remains visible under the viewer's low-Z rule.
    high_tag = 2**31 - 1
    m = SimpleNamespace(floor=[0, high_tag, -1, 9, 9], meta={})
    lo, hi = boxes([3., 14., -8., -7., -6.], [5., 15., 22., -5., -4.])
    before = lo.copy()
    floors = catalogue(m, lo, hi)
    np.testing.assert_array_equal(lo, before)
    assert [f.name for f in floors.levels] == ["Floor 9", "Floor 0", f"Floor {high_tag}"]
    assert [f.ids for f in floors.levels] == [(3, 4), (0,), (1,)]
    assert (floors.bottom, floors.top) == (-8., 22.)
    for floor in floors.levels:
        assert lo[2, 2] < floor.cut
    assert floors.levels[0].cut == 3.
    # A later committed change supplies new boxes, without rewriting tags.
    lo[0, 2], hi[0, 2] = 18., 20.
    changed = catalogue(m, lo, hi)
    assert [x.index for x in changed.levels] == [9, high_tag, 0]
    assert changed.levels[0].cut == 14.


def test_upper_storey_outlier_cannot_hide_the_selected_storey():
    m = SimpleNamespace(floor=[40, 90, 90, 90], meta={})
    c = catalogue(m, *boxes([0., -2., 4., 4.], [2., 6., 6., 6.]))
    assert 0. < c.levels[0].cut <= 4.


def test_shared_height_advances_to_the_next_distinct_elevation():
    m = SimpleNamespace(floor=[9, 0, 7], meta={})
    c = catalogue(m, *boxes([5., 5., 8.], [6., 7., 9.]))
    assert c.shared_height
    assert [(f.index, f.cut) for f in c.levels] == [(0, 8.), (9, 8.), (7, 9.)]


def test_no_labels_still_allows_manual_cut_in_world_metres():
    m = SimpleNamespace(floor=[-1, -1], meta={})
    c = catalogue(m, *boxes([-21., -4.], [-16., -2.]))
    assert c.levels == ()
    assert manual_height(" -10.125 ", c) == -10.125
    assert manual_height("-2", c) == -2.
    for value in (None, "", "NaN", "-inf", "inf", "floor 4", "-21", "-22", "0"):
        assert manual_height(value, c) is None


def test_empty_and_sub_ulp_heights_never_hide_the_selected_base():
    empty = catalogue(SimpleNamespace(floor=[], meta={}), [], [])
    assert empty.levels == () and manual_height("0", empty) is None
    z = 1e7
    above = np.nextafter(z, np.inf)
    collapsed = catalogue(SimpleNamespace(floor=[7], meta={}), *boxes([z], [z]))
    assert collapsed.levels[0].cut > z
    thin = catalogue(SimpleNamespace(floor=[7, 8, 8, 8], meta={}),
                     *boxes([z, z, above, above], [above] * 4))
    assert thin.levels[0].cut == above
    assert slider_height(.01, thin) == slider_height(100., thin) == above


def test_controls_frame_declared_members_and_restore_without_camera_callbacks(monkeypatch):
    # Only the callback contract is exercised here. Kit owns visual layout.
    ui = MagicMock()
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(ui=ui))
    monkeypatch.setitem(sys.modules, "omni.ui", ui)
    monkeypatch.setitem(sys.modules, "plant_tools", SimpleNamespace(guarded_field=lambda app, widget: widget))
    spec = spec_from_file_location("floor_ui_under_test", INTERVIEW / "floor_controls.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    app = MagicMock(_column=False)
    app.demo.scenario.model = SimpleNamespace(floor=[6, 4, -1], meta={})
    app.demo.scenario.editor.revision = 0
    app.view._box_lo, app.view._box_hi = boxes([8., 3., 1.], [9., 4., 11.])
    app.view.cut_height = None
    controls = module.FloorControls(app)
    controls.reset()
    assert controls.label == "All heights"
    assert not controls.show(5) and controls.show(4)
    app.show_floor.assert_called_once_with((1,), 8., "Floor 4")
    app.view.cut_height = 8.
    controls.refresh()
    assert controls.source_index == 4
    previous_show = ui.Button.call_args.kwargs["clicked_fn"]
    # Restoring a pre-existing cut must not re-estimate it after a reload.
    app.view._box_lo[0, 2] = 7.
    controls.reset()
    controls.restore(8., 4)
    assert controls.source_index == 4 and "Floor 4" in controls.label
    controls.combo.model.get_item_value_model().set_value.assert_called_with(1)
    controls.field.model.set_value.assert_called_with("8.0")
    controls.combo.model.get_item_value_model().as_int = 1
    previous_show()
    assert app.show_floor.call_count == 1
    app.show_outside.assert_not_called()
    controls.field.model.as_string = "inf"
    controls._apply()
    assert app.show_floor.call_count == 1
    controls.field.model.as_string = "5.25"
    controls._apply()
    app.show_floor.assert_called_with(None, 5.25, "Custom")
    assert controls.source_index is None
    app._column = True
    controls.refresh()
    assert not controls.box.visible and not controls.show(4)
