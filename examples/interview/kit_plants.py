"""Independent inputs for Kit acceptance. No production module uses their expected IDs."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from fabclash.plant_io import load_plant


def plant_checks(app, out, expect, shows, shot, frames, click, drive):
    import omni.kit.ui_test as ui_test
    from pxr import Gf

    def project(point):
        q = app.viewport.world_to_ndc.Transform(Gf.Vec3d(*map(float, point)))
        frame = app.viewport_window.frame
        return ui_test.Vec2(frame.screen_position_x + (q[0] + 1) * frame.computed_width / 2,
                            frame.screen_position_y + (1 - q[1]) * frame.computed_height / 2)

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    try:
        from verify_generality import generate
    finally:
        sys.path.pop(0)

    sc = app.demo.scenario
    tools = app.tools
    expect("external startup", (sc.external, len(sc.model)), (True, 4))
    click(app.scan_all)
    expect("workshop", len(app.rows), 1)
    click(app.visible_buttons[0])
    expect("imported conflict", (app.edit_a.enabled, app.fix_button.enabled), (False, True))
    np.testing.assert_allclose(app.selected_row["overlap_m3"], .1)
    shot("44_workshop")
    click(app.fix_button)
    expect("select movable side", (app.mode, app.demo.members()), ("Layout", (1,)))
    def preview(mm):
        app.fields[0].model.set_value(str(mm))
        app.inputs.apply()
        frames(6)

    preview(2000)
    expect("workshop layout", app.commit_button.enabled, True)
    shot("49_target")
    click(app.commit_button)
    click(app.tabs["Measure"])
    expect("same revision", (app.demo.revision, app._column), (1, False))
    np.testing.assert_allclose(app.selected_row["surface_gap_m"], 1.9)
    shot("45_measured")
    click(app.tabs["Inspect"])
    expect("layout affected plant", len(app.rows), 0)
    tools.file.collapsed = False
    path = Path(out)/"workshop-edited.json"
    tools.path.model.set_value(str(path))
    click(tools.save)
    np.testing.assert_allclose(load_plant(path).editor.transform(1)[0, 3], 2.9)
    tools.path.model.set_value(str(Path(out)/"absent.json"))
    tools.open()
    tools.open()
    expect("failed load retained plant", app.demo.scenario is sc, True)
    tools.file.collapsed = True
    tools.finder.collapsed = False
    tools.search.model.set_value("Z-02")
    click(tools.find)
    expect("matched child", list(tools.buttons), [3])
    click(tools.buttons[3][0])
    expect("selected assembly", (app.mode, app.demo.members()), ("Move", (2, 3)))
    np.testing.assert_allclose(app.demo.home_xyz_mm(), (7000, 1500, 6000))
    frames(15)
    start = app.inputs.gizmo.handle_position("X")
    drive(ui_test.emulate_mouse_drag_and_drop(project(start), project(start + [.15, 0., 0.])))
    frames(8)
    dx = app.inputs.coords.mm[0]
    expect("drag selected child", (100 < dx < 200, app.commit_button.enabled), (True, True))
    print(f"[app] external child X drag {dx:.3f} mm", flush=True)
    preview(300)
    click(app.commit_button)
    expect("group committed", app.demo.revision, 2)
    for i in (2, 3):
        np.testing.assert_allclose(app.demo.pose(i)[0, 3], 7.3)
    click(app.tabs["Inspect"])
    scene, _ = generate()
    path = Path(out)/"ten-floors.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    tools.file.collapsed = False
    tools.path.model.set_value(str(path))
    click(tools.load)
    expect("open guarded", app.demo.scenario is sc, True)
    click(tools.load)
    expect("new editor", len(app.demo.scenario.model), 10000)
    plant = app.demo.scenario.plant
    start = perf_counter()
    app.check_plant()
    elapsed = perf_counter() - start
    expect("large report", (len(app.rows), len(app.visible_buttons)), (1000, 20))
    print(f"[app] 1,000 measured rows + first page dispatch {elapsed:.3f} s, before rendering", flush=True)
    app.page_field.model.set_value(42)
    click(app.go_button)
    expect("page 42", min(app.visible_buttons), 820)
    shot("46_thousand")
    click(app.visible_buttons[820])
    expect("row 821", app.selected_row["a"], app.rows[820]["a"])
    click(app.back_button)
    expect("same page", app.page_no, 42)
    app.result_query.model.set_value("M0015")
    app.find_results()
    expect("filtered count", len(app.visible_buttons), 1)
    click(next(iter(app.visible_buttons.values())))
    click(app.tabs["Measure"])
    expect("measured real pair", {app.selected_row[k] for k in ("a","b")},
           {plant.ids["P0015"], plant.ids["M0015"]})
    np.testing.assert_allclose(app.selected_row["shortfall_m"], .002)
    shot("47_shortfall")
    click(app.tabs["Edit"])
    expect("use only movable side", (app.mode,app.demo.members()), ("Layout",(plant.ids["M0015"],)))
    preview(2000)
    expect("single repair", app.frame["after_count"], 999)
    click(app.commit_button)
    click(app.tabs["Move"])
    preview(-3000)
    expect("transport crosses post", (app.reply.status, app.commit_button.enabled), ("BLOCKED",False))
    shot("48_crossing")
    app.cancel()
    click(app.tabs["Inspect"])
    expect("stayed in same plant", (app.demo.scenario.plant is plant, app.demo.revision, len(app.rows)), (True,1,999))
    expect("no empty page after repair", (len(app.visible_buttons), app.page_no), (20, 1))
    # Select an already-clear pair absent from the findings list.
    for source, operation in (("P0000", 1), ("M0000", 2)):
        tools.finder.collapsed = False
        tools.search.model.set_value(source)
        click(tools.find)
        click(tools.buttons[plant.ids[source]][operation])
    click(app.measure_now)
    expect("measured passing IDs", (app.selected_row["a"], app.selected_row["b"]),
           (plant.ids["P0000"], plant.ids["M0000"]))
    np.testing.assert_allclose(app.selected_row["surface_gap_m"], .108)
    expect("passing pair verdict", app.selected_row["verdict"], "CLEAR")
    print("[app] PLANT CHECKS OK", flush=True)
