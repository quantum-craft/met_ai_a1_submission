"""Exercise the finder callbacks without starting Kit or moving the real mouse."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
INTERVIEW = ROOT / "examples" / "interview"


class Widget:
    """Minimal widget/model double for the controls constructed by PlantTools."""

    def __init__(self, text="", *items, **kwargs):
        self.model = self
        self.text, self.items = text, items
        self.visible = self.enabled = True
        self.__dict__.update(kwargs)
        self.changed = None
        self.set_value(text)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def clear(self):
        pass

    def get_item_value_model(self):
        return self

    def add_value_changed_fn(self, fn):
        self.changed = fn

    def set_value(self, value):
        self.as_string, self.as_int = str(value), value
        if self.changed:
            self.changed(self)

    def add_begin_edit_fn(self, fn):
        pass

    def add_end_edit_fn(self, fn):
        pass


@pytest.fixture()
def tools(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(INTERVIEW))
    import controller

    ui = SimpleNamespace(**dict.fromkeys(
        "CollapsableFrame VStack HStack Label Button ComboBox StringField IntField".split(), Widget))
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(ui=ui))
    monkeypatch.setitem(sys.modules, "omni.ui", ui)
    spec = spec_from_file_location("finder_under_test", INTERVIEW / "plant_tools.py")
    finder = module_from_spec(spec)
    spec.loader.exec_module(finder)

    plant = json.loads((ROOT / "examples/plants/workshop.json").read_text(encoding="utf-8"))
    # A misleading source ID should not turn a post into a precision device.
    plant["objects"][0]["id"] = "precision-bay-post"
    for i in range(6):
        plant["objects"].append(dict(plant["objects"][1], id=f"Unit-{i}", position=[20 + 2*i, 0, 0]))
    path = tmp_path / "plant.json"
    path.write_text(json.dumps(plant), encoding="utf-8")
    app = SimpleNamespace(demo=controller.Demo(plant=path), mode="Inspect", measure_side="a",
                          measure_picks={"a": None, "b": None}, located_id=None, alert=Widget(),
                          inputs=Mock(dirty=False, busy=False), edit_body=Mock(),
                          locate_object=Mock(), set_measure_body=Mock())
    tools = finder.PlantTools(app)
    tools.reset()
    return tools


def test_selection_preserves_search_page_and_dispatches_to_active_side(tools):
    app = tools.app
    tools.search.model.set_value("Unit")
    tools.find.clicked_fn()
    tools.next.clicked_fn()
    assert tools.number == 2 and list(tools.buttons) == [9]
    edit, first, second, locate = tools.buttons[9]
    first.clicked_fn()
    app.set_measure_body.assert_called_once_with(9, "a")
    app.mode, app.measure_side = "Measure", "b"
    app.measure_picks["a"] = app.located_id = 9
    tools.update_selection()
    assert tools.number == 2 and tools.search.model.as_string == "Unit"
    assert list(tools.buttons.values()) == [(edit, first, second, locate)]
    assert [b.text for b in tools.buttons[9] if b.visible] == ["Choose second (B)", "Locate"]
    assert tools.labels[9][0].text.startswith("[A] [Viewing]")
    edit.clicked_fn()
    first.clicked_fn()
    app.edit_body.assert_not_called()
    app.set_measure_body.assert_called_once()
    locate.clicked_fn()
    app.locate_object.assert_called_once_with(9)
    tools.prev.clicked_fn()
    second.clicked_fn()  # A delayed callback from page two must be ignored.
    app.set_measure_body.assert_called_once()
    tools.buttons[4][2].clicked_fn()
    app.set_measure_body.assert_called_with(4, "b")


def test_role_filter_is_exact_and_edit_actions_respect_context(tools):
    assert tools.role.items == ("All roles", "access", "precision", "structure", "tool")
    tools.role_index.set_value(tools.role.items.index("precision"))
    assert list(tools.buttons) == [1, 4, 5, 6, 7]
    tools.search.model.set_value("bay")
    tools.find.clicked_fn()
    assert not tools.buttons
    tools.reset_search()
    assert tools.role_index.as_int == 0 and tools.search.model.as_string == ""
    assert "Floor 0" in tools.labels[0][0].text
    assert not tools.buttons[0][0].enabled
    tools.app.mode = "Move"
    tools.update_selection()
    assert [b.text for b in tools.buttons[1] if b.visible] == ["Edit", "Locate"]
    tools.app.inputs.dirty = True
    tools.buttons[1][3].clicked_fn()
    tools.app.locate_object.assert_not_called()
    tools.app.inputs.dirty = False
    tools.buttons[1][0].clicked_fn()
    tools.app.edit_body.assert_called_once_with(1)


def test_missing_reference_design_uses_declared_permissions(tools):
    import repairs
    a = tools.app
    # Rename the post misleadingly in the fixture. Membership and permissions
    # still come from plant data, never the asset label or search text.
    assert repairs.choice(a.demo, 0).kind == "fixed"
    assert "No reference design" in tools.buttons[0][0].tooltip
    model = a.demo.scenario.model
    for i in range(len(model)):
        if a.demo.scenario.editor.owner(i) != i:
            pick = repairs.choice(a.demo, i)
            assert pick.kind == "move"
            assert "No reference design" in pick.note and "whole group" in pick.note
            a.demo.select_object(i)
            a.mode = "Layout"
            tools.update_selection()
            assert "[Editing]" in tools.labels[i][0].text
            break
    else:
        pytest.fail("expected a group child")
