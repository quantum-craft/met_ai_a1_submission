"""Scene-dependent GUI choices must keep working after changing names and local IDs."""
from pathlib import Path
import sys

import numpy as np
import pytest

from fabclash import Editor, fab, shapes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "interview"))
import controller as ctl  # noqa: E402
import inspection  # noqa: E402
import presentation  # noqa: E402
from workflow import building_key  # noqa: E402


@pytest.mark.parametrize("equipment", [0, 1])
def test_reference_choice_uses_declared_design_and_live_geometry(equipment, monkeypatch):
    demo = ctl.Demo(plant=ROOT / "examples/plants/workshop.json")
    design = fab.FabModel(keep_geometry=True)
    design.add_mesh("test shape", shapes.box())
    for i in (0, 1):
        role = fab.PRECISION if i == equipment else fab.STRUCT
        design.place("test shape", shapes.xform((3 * i, 0, 0)), role, tag=f"part-{i}")
    model = design.copy()
    model.xf[equipment][0, 3] = model.xf[1 - equipment][0, 3] + .8
    model.tag[equipment] = "renamed"
    sc = ctl.Scenario("unrelated", model, [], np.array([1., 0., 0.]), editor=Editor(model.build()),
                      links={equipment: (equipment,)}, design=design)
    demo._activate(sc)
    monkeypatch.setattr(inspection, "STAIR_PAIR", (999, 777))
    demo.select_stair_machine()
    assert demo.members() == (equipment,)
    inspector = inspection.Inspector(demo)
    source, = inspector.scan("equipment_structure")["rows"]
    pair = source["a"], source["b"]
    assert inspector.reference_body(pair) == equipment
    report = inspector.compare(pair)
    assert report["pair"] == pair and report["after_count"] == 0
    assert report["before_count"] == 1 and demo.revision == 0
    assert building_key(demo) is design
    sc.design = None
    assert inspector.reference_body(pair) is None
    with pytest.raises(ValueError, match="alternative"):
        inspector.compare(pair)


def test_pair_camera_does_not_infer_geometry_from_asset_name():
    region = dict(region_box_m=((1., 2., 5.), (1.1, 2.2, 6.)))
    row = dict(complete=True, regions=[region], name_a="slab", name_b="stair", **region)
    renamed = dict(row, name_a="x", name_b="y")
    for close in (True, False):
        np.testing.assert_array_equal(presentation.camera_for(row, close=close),
                                      presentation.camera_for(renamed, close=close))
