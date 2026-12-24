"""Bounded GUI lists, stale IDs and permission checks with no Kit dependency."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "interview"))
import catalog
import controller
import inspection
import repairs


def test_page_boundaries_and_object_search():
    items = list(range(1000))
    assert catalog.page(items, 42).items[0] == 820
    assert [i for n in range(1, 51) for i in catalog.page(items, n).items] == items
    assert catalog.page([], 0).items == ()
    assert catalog.page(items[:-1], 80).items[-1] == 998
    assert catalog.page(items, -20).number == 1
    demo = controller.Demo(plant=ROOT / "examples/plants/workshop.json")
    model = demo.scenario.model
    assert catalog.matching(model, "p-01") == [1]
    assert catalog.matching(model, "precision") == [1]
    assert catalog.matching(model, "#3") == [3]
    assert not catalog.matching(model, "#4")
    rows = inspection.Inspector(demo).scan()["rows"]
    assert catalog.matching_rows(rows, [0], model, "P-01") == [0]
    assert catalog.matching_rows(rows, [0], model, "#2") == []


def test_failed_import_keeps_live_scene_and_old_rows_expire_after_open(tmp_path):
    demo = controller.Demo(plant=ROOT / "examples/plants/workshop.json")
    sc = demo.scenario
    one, = inspection.Inspector(demo).scan()["rows"]
    bad = tmp_path / "incomplete.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        demo.open_plant(bad)
    assert sc is demo.scenario and repairs.choices(demo, one)
    other = tmp_path / "different.json"
    sc.plant.save_copy(other)
    demo.open_plant(other)
    assert not repairs.choices(demo, one)
    demo.select_object(3)
    assert demo.members() == (2, 3)
    for bad_id in (True, -1, 4, 0):
        with pytest.raises(ValueError):
            demo.select_object(bad_id)
        assert demo.members() == (2, 3)
