"""Exercise the actual Edit controls in the isolated --check-workflow Kit process."""
import time

import numpy as np

from pxr import Gf

from kit_measure import pointer


def check_edit(a, update, shot=lambda name: None):
    """Run on the four-object workshop, including its reordered/renamed variant."""
    def frames(count=7):
        for _ in range(count):
            update()

    click, _, _ = pointer(frames)
    demo = a.demo
    sc = demo.scenario
    ui = a.measure_ui
    cmp = a.compare_ui
    from fabclash.fab import PRECISION
    moving = next(i for i, role in enumerate(sc.model.cls) if role == PRECISION)
    child = next(i for i in range(len(sc.model)) if sc.editor.owner(i) != i)
    parent = sc.editor.owner(child)

    def pick(i):
        a.locate_object(i)
        frames()
        click(ui.pick_buttons["edit"])
        assert ui.side == "edit" and a.inputs.gizmo._geometry is None
        # The viewport center can miss a non-box mesh. Aim through the
        # interior of a real face, including after the fixture is reordered.
        model = sc.model
        vertices, triangles = model.geometry[model.mesh_names[model.mesh[i]]]
        local = np.asarray(vertices)[np.asarray(triangles)[0]].mean(axis=0)
        pose = demo.pose(i)
        point = pose[:3, :3] @ local + pose[:3, 3]
        ndc = a.viewport.world_to_ndc.Transform(Gf.Vec3d(*map(float, point)))
        canvas = ui.picker._canvas
        click(canvas, ndc[0] * canvas.computed_width * .5, -ndc[1] * canvas.computed_height * .5)
        deadline = time.monotonic() + 1.5
        while not ui.hit_ids and time.monotonic() < deadline:
            update()
        frames()
        shot("pick")
        assert ui.picker.current and i in ui.hit_buttons and ui.hit_buttons[i].enabled, (ui.prompt.text, ui.hit_ids)
        click(ui.hit_buttons[i])
        frames()
        assert sc.anchor == i and a.free_edit and not ui.side and a.located_id is None
        assert a.inputs.gizmo._geometry is not None
        np.testing.assert_allclose(a.inputs.gizmo._center, a.view.body_center(i))

    a.enter_edit()
    assert a.mode == "Pick"
    pick(moving)
    assert a.mode == "Move"
    old = demo.pose(moving).copy()
    a.fields[0].model.set_value("2000")
    a.inputs.apply()
    assert a.frame["end_status"] == "CLEAR" and not a.commit_button.enabled
    assert a.frame["path_status"] == "BLOCKED"
    cmp.compare()
    assert cmp.result["resolved"] and not a.commit_button.enabled
    a.cancel()
    assert cmp.result is None and demo.revision == 0
    a.switch_mode("Layout")
    ui.set_mode("ghost")
    a.fields[0].model.set_value("2000")
    a.inputs.apply()
    frames()
    assert "Path not checked" in a.scenario_label.text and a.commit_button.enabled
    assert not ui.pick_buttons["edit"].enabled
    tid = a.frame["target_id"]
    pose, cut = a.camera_pose(), a.view.cut_height
    for mode in ("context", "isolate", "ghost"):
        ui.set_mode(mode)
        frames()
        assert a.view.background_mode == mode and a.view.cut_height == cut
        assert a.motion.is_current(tid) and a.commit_button.enabled
        assert a.view.foreground_ids == {moving} and a.inputs.gizmo._geometry is not None
        for actual, expected in zip(a.camera_pose(), pose):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
    ui.reveal_pair()
    assert a.view.reveal is not None
    ui.reveal_pair()
    assert a.view.reveal is None
    cmp.compare()
    frames()
    assert len(cmp.result["resolved"]) == 1 and not cmp.result["added"]
    shot("diff")
    for side in ("before", "after"):
        cmp.show(side)
        frames()
        assert not a.commit_button.enabled and not a.inputs.gizmo._geometry
        assert a.view._looks["committed" if side == "before" else "target"] == "committed"
        assert a.view._looks["target" if side == "before" else "committed"] is None
        a.commit()
        np.testing.assert_array_equal(demo.pose(moving), old)
        assert a.motion.is_current(tid) and demo.revision == 0
        shot(side)
    cmp.show(None)
    # Use the on-screen result even when a short viewport requires scrolling.
    frames()
    button = cmp.page.buttons[0]
    a.scroll.scroll_y += button.screen_position_y - a.scroll.screen_position_y - 20
    a.window.frame.invalidate_raster()
    frames()
    click(button)
    assert a._detail and a.selected_row["pose_kind"] == "committed"
    assert a.demo.revision == 0 and a.motion.is_current(tid)
    a.back()
    assert a.commit_button.enabled and cmp.result is not None
    cmp.scope.set_value(1)
    assert cmp.result is None and a.commit_button.enabled
    cmp.compare()
    assert cmp.result["scope"] == "equipment_structure"
    assert len(cmp.result["resolved"]) == 1
    cmp.show("after")
    cmp.reset()
    assert a.commit_button.enabled and a.inputs.gizmo._geometry is not None
    a.commit()
    frames()
    assert demo.revision == 1 and a.undo_button.enabled
    assert a.view.background_mode == "ghost" and cmp.result is None
    target = demo.pose(moving).copy()
    np.testing.assert_allclose(target[:3, 3] - old[:3, 3], (2., 0., 0.))
    click(a.undo_button)
    assert demo.revision == 2 and a.redo_button.enabled and "BLOCKED" in a.alert.text
    np.testing.assert_array_equal(a.view._committed[moving], old)
    assert not a.commit_button.enabled and a.inputs.coords.mm == (0., 0., 0.)
    shot("undo")
    click(a.redo_button)
    assert demo.revision == 3 and "CLEAR" in a.alert.text
    np.testing.assert_array_equal(a.view._committed[moving], target)
    assert a.inputs.coords.mm == (2000., 0., 0.)
    print("[edit] comparison and history passed", flush=True)

    a.show_outside()
    a.volumes.model.set_value(True)
    pick(child)
    assert a.mode == "Layout" and a.view.background_mode == "ghost"
    assert set(demo.members()) == {child, parent} == a.view.foreground_ids
    before = demo.poses()
    a.fields[2].model.set_value("3000")
    a.inputs.apply()
    frames()
    assert a.commit_button.enabled and not a.undo_button.enabled
    assert a.history_step("undo") is None and demo.revision == 3
    shot("group")
    a.commit()
    assert demo.revision == 4
    a.edit_body(moving, layout=False)
    assert sc.anchor == moving
    a.history_step("undo")
    assert demo.revision == 5 and sc.anchor == moving
    for i in (child, parent):
        np.testing.assert_allclose(a.view._committed[i], before[i])
    a.fields[0].model.set_value("300")
    a.inputs.apply()
    assert a.commit_button.enabled
    a.commit()
    assert demo.revision == 6 and not demo.can_redo
    # Both edits fit the displacement fields, but two history steps can
    # exceed their range relative to a newly selected origin.
    start = demo.pose(moving).copy()
    for _ in range(2):
        a.edit_body(moving, layout=True)
        a.fields[0].model.set_value("800000")
        a.inputs.apply()
        assert a.commit_button.enabled
        a.commit()
    a.edit_body(moving, layout=True)
    for _ in range(2):
        assert a.history_step("undo")["status"] == "ACCEPTED"
    np.testing.assert_array_equal(demo.pose(moving), start)
    assert a.inputs.coords.mm == (0., 0., 0.) and "origin reset" in a.alert.text
    a.switch_mode("Inspect")
    assert not a.rows and a.view.background_mode == "context"
    print("[edit] group reselection and branch passed", flush=True)
