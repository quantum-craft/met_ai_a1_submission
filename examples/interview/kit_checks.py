"""Checks run inside the live Kit process. Use the same entry points as the panel."""
import numpy as np
from pxr import UsdGeom, Usd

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
    expect("injected edit preserves machine", app.mode, "Layout")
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
