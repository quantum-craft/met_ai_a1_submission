"""Run inside the isolated Kit test process on the injected fixture only."""
import time
import numpy as np
from pxr import UsdShade
from fabclash.fab import PRECISION


def check_measure(a, update, shot=lambda name: None):
    def frames(count=6):
        for _ in range(count):
            update()

    def search():
        batch.start()
        deadline = time.monotonic() + 60.
        while batch.iterator is not None:
            assert time.monotonic() < deadline
            batch.step()
            update()
        print("[measure]", batch.info.text, flush=True)
        assert batch.job is not None and batch.job.finished, batch.info.text
        frames()

    def same(pose):
        for x, y in zip(pose, a.camera_pose()):
            np.testing.assert_allclose(x, y, rtol=1.e-5, atol=1.e-4)

    a.switch_mode("Measure")
    a.reset_pair()
    a.show_outside()
    batch, ui = a.batch, a.measure_ui
    model = a.demo.scenario.model
    i = next(k for k, role in enumerate(model.cls) if role == PRECISION)
    click, event, Event = pointer(frames)

    def pick(side, target):
        a.tools.select(target, "locate")
        frames()
        click(ui.pick_buttons[side])
        assert ui.side == side
        canvas = ui.picker._canvas
        before = dict(a.measure_picks)
        event(canvas, Event.MOVE)
        event(canvas, Event.LEFT_BUTTON_DOWN)
        event(canvas, Event.MOVE, dx=32)
        event(canvas, Event.MOVE)
        event(canvas, Event.LEFT_BUTTON_UP)
        assert ui.side == side and not ui.hit_ids and before == a.measure_picks
        click(canvas)
        # A click can arrive after the next few frames while Kit resolves
        # a possible double click. Wait for its result, never repeat the input.
        deadline = time.monotonic() + 1.5
        while ui.side and not ui.hit_ids and time.monotonic() < deadline:
            update()
        if ui.side:
            assert ui.picker.current and ui.candidates.visible and target in ui.hit_ids, (ui.prompt.text, ui.hit_ids)
            shot("candidates" if side == "a" else "candidates_b")
            # Let Kit lay out the first page, then use the displayed button.
            # Never issue a second selection and replace the locator in one frame.
            frames()
            click(ui.hit_buttons[target])
            frames()
        assert not ui.side and not ui.picker.enabled
        assert a.measure_picks[side] == target

    pick("a", i)
    assert a.measure_picks["b"] is None
    first_asset = model.mesh_names.index("column")
    column = next(j for j, mesh in enumerate(model.mesh) if mesh == first_asset)
    pick("b", column)
    assert a.pair_ready and a.measure_picks["a"] == i
    a.reset_pair()
    frames()
    pick("a", i)
    shot("selected")
    ui.set_mode("ghost")
    frames()
    assert a.view.visible_body(i, include_background=False)
    shot("located_ghost")
    a.return_from_locator()
    a.floor_controls.show(model.floor[i])
    frames()
    batch.box.collapsed = True
    assert a.view.background_mode == "ghost"
    batch.box.collapsed = False
    batch.b.query.model.set_value("column")
    batch.b.choose_asset("column")
    assert len(batch.b.ids) == 2772
    search()
    assert batch.job.complete and all(r["a"] == i for r in batch.job.rows)
    assert all(r["b"] in batch.b.ids for r in batch.job.rows)
    shot("nearest")
    entry = batch.job.rows[0]
    batch.open(entry, batch._generation)
    frames()
    r = a.selected_row
    assert a._detail and (r["a"], r["b"]) == (i, entry["b"])
    assert r["surface_gap_m"] == entry["surface_gap_m"]
    print("[measure] pair", i, r["b"], r["surface_gap_m"], flush=True)
    pose = a.camera_pose()
    for mode in ("context", "ghost", "isolate"):
        ui.set_mode(mode)
        frames()
        assert a.view.background_mode == mode
        assert a.selected_row is r and a.demo.revision == 0
        assert a.view.foreground_ids == {r["a"], r["b"]}
        same(pose)
        if mode == "ghost":
            shader = UsdShade.Shader.Get(a.stage, "/World/Looks/structure/Shader")
            for opacity in (0, 4, 12, 8):
                ui.opacity_control.model.set_value(opacity)
                frames(3)
                np.testing.assert_allclose(shader.GetInput("opacity").Get(), opacity/100.)
                same(pose)
        shot(mode)
    a.focus()
    frames()
    shot("focused")
    a.back()
    assert batch.job.finished and batch.box.visible
    batch.query_mode.set_value(1)
    batch.value.model.set_value(str(entry["surface_gap_m"]))
    search()
    assert batch.job.status == "REVIEW" and batch.job.pending
    edge = next(r for r in batch.job.rows if r["radius_boundary"])
    batch.open(edge, batch._generation)
    assert a._detail and "search radius" in a.alert.text
    a.back()
    batch.query_mode.set_value(0)
    batch.a.index.set_value(1)
    batch.a.role.set_value(batch.a.roles.index("precision")+1)
    search()
    assert batch.job.total == 57 and not batch.job.missing and len(batch.job.rows) == 114
    batch.query_mode.set_value(1)
    search()
    assert len(batch.job.rows) == 334
    assert sum(model.floor[r["a"]] != model.floor[r["b"]] for r in batch.job.rows) == 134
    batch.page(1)
    batch.value.model.set_value("0")
    search()
    assert not batch.job.rows and batch.job.missing == 57
    assert batch.sources.visible and not batch.switch_list.visible
    assert set(batch.source_ids) == set(batch.a.ids)
    assert set(batch.job.unranked.values()) == {"outside_radius"}
    batch.b.index.set_value(3)
    a.tools.search.model.set_value("precision")
    batch.b.add_matches()
    assert set(batch.b.ids) == set(a.tools.matches) and len(batch.b.ids) > 5
    batch.b.change_members(())
    batch.b.add()
    assert batch.b.ids == (entry["b"],)
    batch.order.set_value(1)
    batch.query_mode.set_value(0)
    search()
    assert batch.job.total == 57 and batch.job.complete
    batch.start()
    a.reset_pair()
    assert batch.job is None and batch.iterator is None
    ui.set_mode("context")
    ui.detail_mode = "isolate"
    batch.reset()
    a.refresh_view()
    a.tools.reset_search()
    a.show_outside()
    frames()
    print("[measure] new controls passed", flush=True)


def pointer(frames):
    from omni import appwindow
    from omni.ui import Workspace
    from carb.input import MouseEventType as Event, acquire_input_provider

    def event(widget, kind, dx=0, dy=0):
        # Inject into this --no-window Kit instance only. No OS cursor calls.
        device = appwindow.get_default_app_window().get_mouse()
        scale = Workspace.get_dpi_scale()
        x = scale * (widget.screen_position_x + widget.computed_width * .5 + dx)
        y = scale * (widget.screen_position_y + widget.computed_height * .5 + dy)
        pos = x / Workspace.get_main_window_width(), y / Workspace.get_main_window_height()
        acquire_input_provider().buffer_mouse_event(device, kind, pos, 0, (x, y))
        frames(4)

    def click(widget, dx=0, dy=0):
        for kind in (Event.MOVE, Event.LEFT_BUTTON_DOWN, Event.LEFT_BUTTON_UP):
            event(widget, kind, dx, dy)

    return click, event, Event


def check_unranked(a, update, expected, shot=lambda _: None):
    """Inspect every missing source ID in a renamed external plant, plus the actual UI."""
    def frames(n=7):
        for _ in range(n):
            update()

    click, _, _ = pointer(frames)

    def press(button):
        frames()
        a.scroll.scroll_y += button.screen_position_y - a.scroll.screen_position_y - 70
        a.window.frame.invalidate_raster()
        frames()
        click(button)
        frames()

    a.switch_mode("Measure")
    a.reset_pair()
    a.show_outside()
    batch = a.batch
    batch.box.collapsed = False
    for group, role in ((batch.a, "precision"), (batch.b, "structure")):
        group.index.set_value(1)
        group.role.set_value(1 + group.roles.index(role))
    batch.order.set_value(0)
    batch.query_mode.set_value(1)
    batch.value.model.set_value("0.03")
    batch.start()
    end = time.monotonic() + 60
    while batch.iterator is not None:
        assert time.monotonic() < end
        batch.step()
        update()
    job, token = batch.job, batch._generation
    assert len(expected) == job.missing == 4000 and set(job.unranked) == expected
    assert len(job.rows) == 1000 and not expected.intersection(r["a"] for r in job.rows)
    assert batch.switch_list.visible and not batch.sources.visible
    batch.page(3)
    shot("ranked")
    press(batch.switch_list)
    assert batch.sources.visible and not batch.results.box.visible
    assert batch.source_ids == tuple(sorted(expected))
    page = batch.source_page
    page.jump.model.set_value(800)
    press(page.go)
    assert page.number == 799 and not page.next.enabled
    i = max(expected)
    assert f"#{i} " in page.buttons[-1].text
    assert "within radius" in page.buttons[-1].text
    shot("unranked")
    field = batch.source_filter.model
    field.set_value("no such object")
    assert not batch.source_ids and page.empty.visible
    field.set_value(a.demo.scenario.model.tag[i].upper())
    assert batch.source_ids == (i,) and page.number == 0
    field.set_value(f"#{i}")
    assert batch.source_ids == (i,)
    pose, rev, picks = a.camera_pose(), a.demo.revision, dict(a.measure_picks)
    press(page.buttons[0])
    assert a.located_id == i and a.measure_picks == picks and not a._detail
    assert a.demo.revision == rev and batch.job is job
    shot("located_source")
    a.return_from_locator()
    frames()
    for actual, original in zip(a.camera_pose(), pose):
        np.testing.assert_allclose(actual, original, rtol=1e-5, atol=1e-4)
    press(batch.switch_list)
    assert not batch.sources.visible and batch.results.number == 3 and batch.results.box.visible
    batch.value.model.set_value("0.5")
    batch.locate_source(i, token)
    assert batch.job is None and not batch.source_ids and a.located_id is None
    assert not batch.switch_list.visible and not field.as_string
    print("[measure] 4000 unranked sources, last page, search, locate and invalidation passed", flush=True)
