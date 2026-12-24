"""Headless Kit checks for app.py --check-workflow. Uses only the process-local input buffer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def check_workflow(a, update):
    def frames(count=8):
        for _ in range(count):
            update()

    def layout(name):
        frames()
        scroll, footer = a.scroll, a.technical
        gap = footer.screen_position_y - scroll.screen_position_y - scroll.computed_height
        print("[workflow]", name, "scroll", round(scroll.computed_height, 1),
              "footer gap", round(gap, 1), a.view_status.text, flush=True)
        assert gap >= 0 and scroll.computed_height > 0 and footer.computed_height > 0
        if a._detail and a.actions.visible:
            # When the window is short, inspect the last controls after scrolling.
            scroll.scroll_y = scroll.scroll_y_max
            # A programmatic scroll alone can leave the old cached frame in place.
            a.window.frame.invalidate_raster()
            frames()
            bottom = a.legend_label.screen_position_y + a.legend_label.computed_height
            last_button = a.fix_button.screen_position_y + a.fix_button.computed_height
            assert last_button <= bottom <= footer.screen_position_y + 1, (
                name, last_button, bottom, scroll.scroll_y, footer.screen_position_y)
            scroll.scroll_y = 0
            a.window.frame.invalidate_raster()
            frames()

    def same_camera(expected):
        frames()
        for actual, want in zip(a.camera_pose(), expected):
            np.testing.assert_allclose(actual, want, rtol=1.e-5, atol=1.e-4)

    def find_role(role):
        from fabclash.fab import CLASS_NAMES
        tools = a.tools
        tools.role_index.set_value(1 + [CLASS_NAMES[x] for x in tools.roles].index(role))
        tools.refresh()
        return next(iter(tools.buttons))

    a.switch_mode("Measure")
    assert not a.selected_row and not a.measure_now.enabled and not a.tools.finder.collapsed
    assert not a.pair_ready and a.measure_picks == dict(a=None, b=None)
    layout("first entry")
    from kit_measure import check_measure
    check_measure(a, update)
    a.cameras.collapsed = False
    assert len(a.floor_controls._floors.levels) == 12 and a.floor_controls.show(0)
    frames()
    camera, cut = a.camera_pose(), a.view.cut_height
    i = find_role("precision")
    assert not a.tools.buttons[i][0].visible
    a.tools.select(i, "a")
    a.tools.select(i, "b")
    assert not a.measure_now.enabled and a.measure_picks == dict(a=i, b=None)
    assert a.tools.buttons[i][2].visible
    a.tools.select(i, "locate")
    frames()
    assert a.stage.GetPrimAtPath(f"/World/locator/o{i}")
    j = find_role("structure")
    a.tools.select(j, "locate")
    frames()
    assert a.located_id == j and a.measure_picks == dict(a=i, b=None)
    a.return_from_locator()
    assert not a.stage.GetPrimAtPath("/World/locator") and a.view.cut_height == cut
    same_camera(camera)
    a.tools.select(j, "b")
    a.measure_ids()
    assert (a.selected_row["a"], a.selected_row["b"]) == (i, j)
    a.swap_pair()
    assert not a.selected_row and a.measure_picks == dict(a=j, b=i)
    a.measure_ids()
    assert (a.selected_row["a"], a.selected_row["b"]) == (j, i)
    a.reset_pair()
    assert not a.selected_row and not a.overlay._last_picks
    a.measure_column(25001)
    a.measure_column(-1)
    assert a._column and a._detail and "Invalid" in a.alert.text
    a.back()
    assert not a._column and not a.selected_row and a.view.cut_height == cut
    a.switch_mode("Inspect")
    assert len(a.rows) == 12
    assert a.floor_controls.show(4)
    a.volumes.model.set_value(True)
    frames()
    pose = a.camera_pose()
    a.open_scan("clean")
    assert a.scans.states["all"] == "CLEAR" and a.scan_time.visible
    assert not a.rows and a.floor_controls.source_index == 4 and a.volumes.model.as_bool
    same_camera(pose)
    a.open_scan("injected")
    assert a.floor_controls.source_index == 4 and a.volumes.model.as_bool
    same_camera(pose)
    assert len(a.rows) == 12
    from kit_inspect import check_inspect, check_external
    check_inspect(a, update)
    multi = next(r for r in a.rows if len(r.get("regions", ())) > 1)
    for scope in ("all", "equipment_structure"):
        a.check_plant(scope)
        a.show_row(next(k for k, row in enumerate(a.rows)
                        if (row["a"], row["b"]) == (multi["a"], multi["b"])))
        assert a.region_bar.visible and len(a.selected_row["regions"]) == 3
        pose, cut = a.camera_pose(), a.view.cut_height
        a.measure_ui.set_mode("ghost")
        visibility = a.view._hidden
        a.measure_ui.reveal_pair()
        assert a.view.reveal and a.view.cut_height == cut and a.view._hidden != visibility
        a.measure_ui.reveal_pair()
        assert a.view.reveal is None and a.view._hidden == visibility
        a.measure_ui.set_mode("isolate")
        same_camera(pose)
        a.next_region()
        assert a._region == 1
        if scope == "equipment_structure":
            a.compare_layout()
            assert a._comparison and not a.rows
            a.original()
            assert len(a.rows) == 1 and a.selected_row["pose_kind"] == "committed"
        layout(scope)
        a.back()
    a.check_plant()
    a.show_row(next(k for k, row in enumerate(a.rows) if row["b"] == 11682))
    assert not a.region_bar.visible
    a.repair_side(1)
    layout("preview")
    a.original()
    assert a.demo.revision == 0 and a.fix_button.enabled
    layout("cancel")

    # Change the dock in this test process only, without grabbing the user's pointer.
    from omni.ui import Workspace
    dock = a.window.dock_id
    initial = Workspace.get_dock_id_width(dock)
    content = a.scroll.computed_width
    try:
        Workspace.set_dock_id_width(dock, initial + 60)
        layout("wider panel")
        assert a.scroll.computed_width > content and a.fix_button.enabled
    finally:
        Workspace.set_dock_id_width(dock, initial)
    layout("restored panel")
    assert abs(a.scroll.computed_width - content) <= 1 and a.fix_button.enabled
    a.switch_mode("Measure")
    layout("measure")
    a.technical.collapsed = False
    layout("expanded")
    a.technical.collapsed = True
    a.back()
    assert len(a.overlay._last_picks) == 2
    previous = a.measure_picks["b"]
    a.switch_mode("Inspect")
    a.set_measure_body(previous, "a")
    assert a.measure_picks == dict(a=previous, b=None) and not a.pair_ready
    a.switch_mode("Inspect")
    a.show_row(next(k for k, row in enumerate(a.rows) if row["b"] == 11682))
    a.repair_side(1)
    a.commit_restore()
    assert a.demo.revision == 1 and len(a.rows) == 11
    layout("commit")
    from kit_measure import pointer
    click, _, _ = pointer(frames)
    assert a.undo_button.enabled and not a.redo_button.enabled
    click(a.undo_button)
    assert a.demo.revision == 2 and len(a.rows) == 12 and "BLOCKED" in a.alert.text
    assert a.redo_button.enabled and not a.undo_button.enabled
    click(a.redo_button)
    assert a.demo.revision == 3 and len(a.rows) == 11 and "Path not checked" in a.alert.text
    layout("history")
    a.open_scan("injected")
    assert not a.undo_button.visible and not a.redo_button.visible
    assert a.demo.revision == 0 and len(a.rows) == 12
    a.switch_mode("Measure")
    assert not a.selected_row and not a.pair_ready
    a.switch_mode("Inspect")

    fixture = Path(__file__).resolve().parents[1] / "plants" / "workshop.json"
    with TemporaryDirectory() as temp:
        path = Path(temp) / "permuted.json"
        data = json.loads(fixture.read_text("utf8"))
        for version in range(2):
            if version:
                data["name"] = "Other building"
                data["objects"].reverse()
                for k, obj in enumerate(data["objects"]):
                    obj.update(id=f"asset-{k:03}", floor=7 if obj["floor"] == 0 else 32)
                    obj["position"][0] += 250
            path.write_text(json.dumps(data), encoding="utf8")
            a.tools.path.model.set_value(str(path))
            a.tools.open()
            assert a.demo.scenario.external and not a.pair_ready and a.view.cut_height is None
            a.switch_mode("Measure")
            moving = find_role("precision")
            a.tools.select(moving, "a")
            fixed = find_role("structure")
            batch = a.batch
            assert batch.job is None
            batch.a.index.set_value(0)
            batch.b.index.set_value(1)
            batch.b.role.set_value(1 + batch.b.roles.index("structure"))
            batch.order.set_value(0)
            batch.query_mode.set_value(0)
            batch.start()
            for _ in range(200):
                if batch.iterator is None:
                    break
                batch.step()
                update()
            assert batch.job.finished and batch.job.complete
            entry = batch.job.rows[0]
            assert entry["a"] == moving and entry["b"] == fixed
            batch.open(entry, batch._generation)
            a.measure_ui.set_mode("ghost")
            assert a.view.foreground_ids == {moving, fixed}
            assert a.selected_row["a"] == moving and a.selected_row["b"] == fixed
            np.testing.assert_allclose(a.selected_row["overlap_m3"], .1)
            layout(f"import {version}")
            a.back()
            assert len(a.overlay._last_picks) == 2
            a.switch_mode("Inspect")
            assert a.floor_controls.show(7 if version else 0)
            frames()
            saved, height = a.camera_pose(), a.view.cut_height
            a.tools.open()
            assert a.view.cut_height == height
            same_camera(saved)
        a.check_plant()
        a.show_row(0)
        a.repair_side(int(a.selected_row["b"] == moving))
        assert a.free_edit and a.demo.scenario.anchor == moving
        from kit_preview import check_preview
        check_preview(a, update, clear_x=180, blocked_x=50)
        a.fields[0].model.set_value("2000")
        a.inputs.apply()
        assert a.commit_button.enabled
        a.commit()
        a.switch_mode("Measure")
        assert a.demo.revision == 1 and a.selected_row["revision"] == 1
        np.testing.assert_allclose(a.selected_row["surface_gap_m"], 1.9)
        layout("new revision")
        a.switch_mode("Inspect")
        assert not a.rows
        # Move the entire upper group and check that the lower floor cut follows.
        top = find_role("tool")
        a.edit_body(top, layout=True)
        old = a.floor_controls._floors.top
        a.fields[2].model.set_value("3000")
        a.inputs.apply()
        assert a.commit_button.enabled
        a.commit()
        np.testing.assert_allclose(a.floor_controls._floors.top, old + 3.)
        layout("changed elevation")
        a.switch_mode("Inspect")
        assert a.floor_controls.show(7)
        assert not a.view.visible_body(top)
        a.show_outside()
        assert a.view.visible_body(top)

        from kit_edit import check_edit
        a.demo.open_plant(path)
        a._mount(False, "Inspect")
        a.show_outside()
        a.check_plant()
        check_edit(a, update)

    check_external(a, update)

    # Only the explicit exercise offers rail presets. A result selection stays generic.
    a.open("injected", placement="Layout")
    assert not a.free_edit and a.preset_buttons.visible
    a.go(1000.)
    assert not a.commit_button.enabled
    a.cancel()
    a.open("move")
    check_preview(a, update, clear_x=180, blocked_x=190)
    a.go(190.)
    assert not a.commit_button.enabled
    a.cancel()
