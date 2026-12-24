"""Checks run inside the live Kit process. Use the same entry points as the panel."""
import numpy as np
from pxr import UsdGeom, Usd

# Scripted inputs only. No editor module imports this table.
EXAMPLES = {
    13692: (4000, 0, 0),          # machine by the stairs
    13833: (0, 1600, 0),          # one cart affects both a tool and its workspace
    13620: (200, 0, 0),           # restore the service gap
    12579: (5000, 0, 0),          # pump below a precision tool
    13625: (200, 0, 0),           # crate touching a tool
    25483: (-15000, 1650, 0),     # stage a duplicate, never delete it
    25484: (0, 1600, 0),          # escape route
    25485: (0, 1600, -1000),      # also lower the suspended box
}

HIT = "/World/Inspection/Intersection"


def workspace_checks(app, expect, shows, shot, frames, click):
    def geometry():
        mesh = UsdGeom.Mesh.Get(app.stage, HIT)
        if not mesh:
            raise AssertionError("missing measured intersection")
        expected = app.selected_row["intersection_mesh"]
        x = np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        actual = pts @ x[:3, :3] + x[3, :3]
        np.testing.assert_allclose(actual, expected["vertices_m"], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
                                      expected["triangles"])

    def no_mesh():
        expect("clear intersection", bool(app.stage.GetPrimAtPath(HIT)), False)

    def select(a):
        app.show_row(next(k for k, r in enumerate(app.rows) if r["a"] == a))

    app.open("injected")
    # Check a rotated asset through the actual instancer and prototype. The
    # display transform may round once but must never apply the rotation twice.
    model = app.demo.scenario.model
    inst = UsdGeom.PointInstancer.Get(app.stage, "/World/Plant")
    indices = inst.GetProtoIndicesAttr().Get()
    targets = inst.GetPrototypesRel().GetTargets()
    expect("all instances", len(indices), len(model))
    xforms = inst.ComputeInstanceTransformsAtTime(
        Usd.TimeCode.Default(), Usd.TimeCode.Default(), UsdGeom.PointInstancer.ExcludeProtoXform,
        UsdGeom.PointInstancer.IgnoreMask)
    rotations = np.stack(model.xf)[:, :3, :3]
    sample = np.argmax(np.max(np.abs(rotations - np.eye(3)), axis=(1, 2)))
    for i in (int(sample), 13692, 11496):
        mesh = UsdGeom.Mesh.Get(app.stage, targets[indices[i]])
        x = np.asarray(xforms[i])
        pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        vertices, _ = model.geometry[model.mesh_names[model.mesh[i]]]
        np.testing.assert_allclose(pts @ x[:3, :3] + x[3, :3],
                                   vertices @ rotations[i].T + model.xf[i][:3, 3],
                                   atol=app.view.display_error_mm * .001 + 1e-12, rtol=0)
    app.check_plant("equipment_structure")
    expect("equipment scope", (len(app.rows), app._report["candidates"]), (1, 2538))
    app.show_row(0)
    shows("stairs", app.pair_label, "880.659 L", "Region 1 of 3", "Interior XYZ")
    geometry()
    expect("detail replaces results", (app.list_box.visible, app.detail_box.visible), (False, True))
    shows("magnitude", app.metric, "880.659 L")
    shows("first location", app.locations[0][0], "1.750000")
    shows("verdict", app.verdict, "BLOCKED")
    shot("20_stairs")
    app.isolate()
    expect("context shows background", app.view._isolated, False)
    app.isolate()
    expect("isolated pair", app.view._isolated, True)
    click(app.only_button)
    expect("overlap isolated", app.view._only, True)
    click(app.region_button)
    shows("second region", app.pair_label, "Region 2 of 3")
    shows("second card", app.secondary, "Region 2 of 3")
    click(app.previous_button)
    shows("previous card", app.secondary, "Region 1 of 3")
    click(app.region_button)
    geometry()
    shot("21_overlap_only")
    app.toggle_intersection()
    no_mesh()
    app.toggle_intersection()
    geometry()
    click(app.compare_button)
    no_mesh()
    expect("avoid mixing committed CUDA counts with trial", app.cuda_button.enabled, False)
    shows("alternative", app.layout_label, "12 -> 11", "1 -> 0", "path not checked")
    expect("alternative scoped list", len(app.rows), 0)
    expect("original machine hidden", 13692 in app.view._hidden, True)
    shot("22_alternative")
    click(app.original_button)
    geometry()
    expect("original intact", len(app.demo.check_plant().rows), 12)
    app.back()
    expect("visibility restored", 13692 in app.view._hidden, False)
    app.check_plant()
    token = app._rows_token
    app.filter_rows("Short")
    shows("shortfall filter", app.rows_title, "4 of 12")
    app.show_row(0, token)
    no_mesh()
    app.filter_rows("All")
    select(220)
    geometry()
    shows("riser", app.pair_label, "23.524 L", "18.000000 / 4.500000 / 5.625000")
    shot("28_riser")
    select(420)
    no_mesh()
    app.focus()
    shows("shortfall", app.pair_label, "10.000 mm", "Short 15.000 mm")
    shot("23_gap")
    select(15231)
    shows("containment", app.pair_label, "Reserved space", "320.000 L", "a_contains_b")
    expect("reserved outline", bool(UsdGeom.Mesh.Get(app.stage, "/World/pair/o15231/Outline")), True)
    geometry()
    select(13625)
    no_mesh()
    shows("volume bound", app.pair_label, "Thin overlap unresolved")
    click(app.tabs["Measure"])
    expect("measure tab", app.mode, "Measure")
    app.column_example.collapsed = False
    for um, margin, verdict, name in ((24999, "-1.000", "BLOCKED", "24_column_short"),
                                       (25000, "+0.000", "CLEAR", "27_column_equal"),
                                       (25001, "+1.000", "CLEAR", "25_column_clear")):
        click(app.column_buttons[um])
        shows("margin", app.secondary, margin)
        shows("column verdict", app.verdict, verdict)
        no_mesh()
        shows("column", app.pair_label, f"Margin {margin} um", verdict)
        shot(name)
    app.id_a.model.set_value(11496)
    app.id_b.model.set_value(13692)
    app.measure_ids()
    geometry()
    app.id_b.model.set_value(11496)
    app.measure_ids()
    no_mesh()
    shows("invalid IDs", app.alert, "Invalid")
    click(app.tabs["Inspect"])
    expect("inspect tab", app.mode, "Inspect")
    expect("return to committed plant", (len(app.rows), app.demo.revision), (12, 0))
    click(app.tabs["Edit"])
    expect("no implicit machine", app.mode, "Pick")
    app.edit_body(13692, layout=True)
    click(app.tabs["Move"])
    app.open_subject("move")
    expect("move tab", app.mode, "Move")
    app.go(215.)
    expect("target details", len(app.rows), 14)
    expect("blocked commit disabled", app.commit_button.enabled, False)
    app.show_row(0)
    shows("measured endpoint", app.pair_label, "96.337 cm3", "target")
    geometry()
    shot("26_drag_detail")
    app.back()
    shows("restored target summary", app.end_label, "End pose    BLOCKED", "14 affected")
    app.go(190.)
    app.go(1000.)
    no_mesh()
    expect("endpoint clear", (len(app.rows), app.frame["end_status"]), (0, "CLEAR"))
    expect("path blocked", (app.reply.status, app.commit_button.enabled), ("BLOCKED", False))
    shows("blocked path", app.path_label, "BLOCKED", "184.995")
    shows("clear target", app.end_status, "CLEAR")
    app.commit()
    app.cancel()
    expect("cancel", (app.demo.revision, app.motion.target_id), (0, None))
    app.preview(50.)
    expect("pending disabled", app.commit_button.enabled, False)
    app.go(50.)
    expect("clear commit", app.commit_button.enabled, True)
    click(app.commit_button)
    app.go(215.)
    click(app.cancel_button)
    expect("cancel kept revision", app.demo.revision, 1)
    np.testing.assert_allclose(app.slider.model.as_float, app.demo.committed_offset_mm(), atol=1e-9, rtol=0)
    np.testing.assert_allclose(app.slider.model.as_float, 50., atol=1e-9, rtol=0)
    app.open("review")
    app.go(200.)
    expect("no unverified move", (app.reply.status, app.commit_button.enabled), ("REVIEW", False))
    frames(10)
    print("[app] WORKSPACE CHECKS OK", flush=True)


def repair_checks(app, expect, shows, shot, frames, click, drive):
    """Choose both sides, cancel a repair, then fix the live scene without resetting it."""
    import omni.kit.ui_test as ui_test
    from pxr import Gf

    def project(point):
        q = app.viewport.world_to_ndc.Transform(Gf.Vec3d(*map(float, point)))
        frame = app.viewport_window.frame
        return ui_test.Vec2(frame.screen_position_x + (q[0] + 1) * frame.computed_width / 2,
                            frame.screen_position_y + (1 - q[1]) * frame.computed_height / 2)

    app.open_scan("injected")
    editor = app.demo.scenario.editor

    def select(body):
        k = next(i for i, r in enumerate(app.rows) if body in (r["a"], r["b"]))
        app.show_row(k)
        expect("live choices", app.actions.visible, True)
        return app.edit_a if app.selected_row["a"] == body else app.fix_button

    def displayed(i):
        xyz = np.asarray(app.view._instancer.GetPositionsAttr().Get()[i], dtype=float)
        np.testing.assert_allclose(xyz, app.demo.pose(i)[:3, 3], rtol=0., atol=1.1e-5)

    step = select(13626)
    frames(30)
    click(step)
    expect("installed tool has services", (app.mode, len(app.demo.members())), ("Layout", 12))
    click(app.return_list)
    expect("selection alone never commits", (app.demo.revision, len(app.rows)), (0, 12))
    order = (13833, 11682, 13620, 13625, 12579, 11698, 25484, 25485, 25483, 11735, 13692)
    for k, body in enumerate(order):
        button = select(body)
        if k == 0:
            shot("40_edit_pair")
        click(button)
        if body in (11682, 11698, 11735):
            expect("preview is read only", (app.restore_button.visible, app.demo.revision), (True, k))
            shows("pipe preview", app.layout_label, "15 pipe parts")
            if body == 11682:
                shot("42_restore")
                click(app.original_button)
                expect("cancel restore", (app.demo.revision, app.selected_row["b"]), (k, body))
                click(app.fix_button)
            click(app.restore_button)
        else:
            expect("edit selected side", (app.mode, app.demo.members()), ("Layout", (body,)))
            if body == 13833:
                frames(15)
                start = app.inputs.gizmo.handle_position("Y")
                drive(ui_test.emulate_mouse_drag_and_drop(project(start), project(start + [0., .15, 0.])))
                frames(8)
                delta = app.inputs.coords.mm[1]
                expect("small cart drag still blocked", (120 < delta < 180, app.reply.status,
                        app.commit_button.enabled), (True, "BLOCKED", False))
                print(f"[app] cart drag {delta:.3f} mm BLOCKED", flush=True)
            for field, value in zip(app.fields, EXAMPLES[body]):
                field.model.set_value(str(value))
            app.inputs.apply()
            expect("fresh preview", (app.commit_button.enabled, app.demo.revision), (True, k))
            if body == 13833:
                shows("cart resolves two", app.path_label, "12 -> 10")
                shot("41_cart")
            click(app.commit_button)
            click(app.return_list)
        expect("same editor", app.demo.scenario.editor is editor, True)
        expect("progress", (app.mode, app.demo.revision, len(app.rows)), ("Inspect", k + 1, 10 - k))
        for moved in order[:k + 1]:
            displayed(moved)
        if k == 2:
            click(app.tabs["Measure"])
            click(app.tabs["Inspect"])
            expect("edits survived reload", len(app.rows), 8)
            displayed(13833)
            displayed(11682)
    shows("last review", app.scan_status, "CLEAR", "0 violations")
    shot("43_repaired")
    print("[app] REPAIR CHECKS OK", flush=True)


def layout_checks(app, expect, shows, shot, frames, click):
    """A clear endpoint can authorize a layout edit but never a physical move."""
    app.open("injected")
    shows("no stale result", app.scan_status, "READY")
    initial = {(r["a"], r["b"]) for r in app.demo.check_plant().rows}
    expect("injected plant", (len(initial), (11496, 13692) in initial), (12, True))
    click(app.scan_building)
    app.show_row(0)
    click(app.fix_button)
    expect("layout subject", (app.mode, app.demo.scenario.name, app.demo.members()),
           ("Layout", "injected", (13692,)))
    shows("endpoint only", app.scenario_label, "Path not checked")
    shows("layout action", app.commit_button, "Commit layout")
    app.go(1000.)
    expect("layout still hits stairs", (app.frame["end_status"], app.commit_button.enabled),
           ("BLOCKED", False))
    app.commit()
    expect("blocked layout kept revision", app.demo.revision, 0)

    app.go(4000.)
    expect("clear layout preview", (app.frame["end_status"], app.frame["path_checked"],
                                    app.frame["path_status"], app.commit_button.enabled),
           ("CLEAR", False, "NOT_CHECKED", True))
    click(app.tabs["Move"])
    expect("mode change revokes permission", (app.demo.members(), app.demo.revision,
                                              app.frame, app.commit_button.enabled),
           ((13692,), 0, None, False))
    app.go(4000.)
    expect("start violation prevents transport", (app.frame["end_status"], app.commit_button.enabled),
           ("CLEAR", False))
    app.commit()
    expect("no transport from stairs", app.demo.revision, 0)

    click(app.tabs["Layout"])
    expect("return requires another preview", (app.frame, app.commit_button.enabled), (None, False))
    app.fields[0].model.set_value("4000")
    click(app.apply_button)
    expect("field only previews", (app.demo.revision, app.frame["xyz_mm"], app.commit_button.enabled),
           (0, (4000., 0., 0.), True))
    shows("layout preview totals", app.end_label, "12 -> 11")
    app.drag_view()
    shot("39_layout")
    click(app.commit_button)
    expect("layout committed", (app.reply.status, app.demo.revision, app.commit_button.enabled),
           ("ACCEPTED", 1, False))
    shows("layout revision", app.revision_label, "revision 1")
    np.testing.assert_allclose(np.asarray(app.view._ops["committed", 13692].Get()).T,
                               app.demo.pose(13692), rtol=0., atol=1e-12)
    click(app.tabs["Inspect"])
    expect("recheck committed layout", (app.demo.revision, len(app.rows)), (1, 11))
    expect("only the stair conflict was removed",
           {(r["a"], r["b"]) for r in app.rows}, initial - {(11496, 13692)})
    app.check_plant("equipment_structure")
    expect("equipment now clear of building", len(app.rows), 0)
    click(app.tabs["Measure"])
    click(app.tabs["Inspect"])
    expect("reloading the view preserves the design", (app.demo.revision, len(app.rows)), (1, 11))
    np.testing.assert_allclose(np.asarray(app.view._ops["committed", 13692].Get()).T,
                               app.demo.pose(13692), rtol=0., atol=1e-12)

    # The same endpoint in the clean machine scene crosses an obstacle.
    app.open("move")
    app.go(1000.)
    expect("transport veto", (app.reply.status, app.commit_button.enabled), ("BLOCKED", False))
    click(app.tabs["Layout"])
    app.go(1000.)
    expect("endpoint permitted", (app.frame["path_checked"], app.commit_button.enabled), (False, True))
    click(app.commit_button)
    click(app.tabs["Move"])
    expect("mode switch keeps committed layout", (app.demo.revision, app.frame,
                                                 app.commit_button.enabled), (1, None, False))
    np.testing.assert_allclose(app.demo.committed_xyz_mm(), (1000., 0., 0.), atol=1e-9, rtol=0.)
    frames(5)
    print("[app] LAYOUT CHECKS OK", flush=True)
