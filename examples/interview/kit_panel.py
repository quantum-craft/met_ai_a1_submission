"""Reproduce the workshop dock/Undo sequence in a fresh, isolated Kit process."""
from pathlib import Path
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from carb.input import KeyboardEventType as E, KeyboardInput as K, acquire_input_provider
import omni.kit.renderer_capture
import omni.ui as ui
from pxr import Gf

from kit_measure import pointer


def check_panel(a, update, directory, dpi):
    out = Path(directory).resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), "Use a new capture directory"
    dock = a.window.dock_id
    capture = omni.kit.renderer_capture.acquire_renderer_capture_interface()
    actual = ui.Workspace.get_dpi_scale()
    assert dpi is None or abs(actual - dpi) < .001
    print("[panel] scale", actual, flush=True)

    def frames(n=8):
        for _ in range(n):
            update()

    click, _, _ = pointer(frames)

    def width(n):
        ui.Workspace.set_dock_id_width(dock, n)
        frames(18)
        assert abs(ui.Workspace.get_dock_id_width(dock) - n) < 2

    def snap(name, *controls):
        frames()
        capture.capture_next_frame_swapchain(str(out / (name + ".png")))
        frames()
        edge = a.viewport_window.frame.screen_position_x
        controls = (*controls, a.tabs["Inspect"], a.scroll, a.technical)
        excess = max(w.screen_position_x + w.computed_width - edge for w in controls)
        print("[panel]", name, ui.Workspace.get_dock_id_width(dock), "right delta", round(excess, 2),
              "scroll", a.scroll.computed_width, a.scroll.computed_height, flush=True)
        assert a.scroll.computed_height > 0 and excess <= 0, name
        assert a.scroll.screen_position_y + a.scroll.computed_height <= a.technical.screen_position_y + 1

    def scroll_to(widget):
        frames()
        a.scroll.scroll_y += widget.screen_position_y - a.scroll.screen_position_y - 30
        a.window.frame.invalidate_raster()
        frames()
        assert a.scroll.screen_position_y - 1 <= widget.screen_position_y < a.technical.screen_position_y

    def check_table():
        z = a.locations[2][0]
        bottom = a.detail_card.screen_position_y + a.detail_card.computed_height
        assert z.screen_position_y + z.computed_height <= bottom + 1, (z.screen_position_y, bottom)

    def pair(name):
        a.scroll.scroll_y = 0
        a.window.frame.invalidate_raster()
        frames()
        snap(name, a.swap_button, a.reset_button, a.measure_ui.pick_buttons["b"],
             a.measure_ui.menu, a.fix_button, a.repair_note, a.redo_button)
        a.scroll.scroll_y = a.scroll.scroll_y_max
        a.window.frame.invalidate_raster()
        frames()
        snap(name + "_bottom", a.fix_button, a.legend_label, a.repair_note)
        check_table()
        if a.note.visible:
            assert a.note.screen_position_y + a.note.computed_height <= a.edit_a.screen_position_y + 1
        if a.overlap_bar.visible:
            assert a.repair_note.screen_position_y + a.repair_note.computed_height <= a.only_button.screen_position_y + 1
            assert a.show_button.screen_position_x + a.show_button.computed_width < a.viewport_window.frame.screen_position_x
        assert a.legend_label.screen_position_y + a.legend_label.computed_height <= a.technical.screen_position_y + 1
        a.scroll.scroll_y = 0
        a.window.frame.invalidate_raster()
        frames()

    # Switch from a one-point result to the two-column gap table.
    width(380)
    a.switch_mode("Inspect")
    a.check_plant()
    a.show_row(next(k for k, row in enumerate(a.rows) if row["a"] == 13625))
    frames()
    a.switch_mode("Measure")
    a.column_example.collapsed = False
    for um, verdict in ((24999, "BLOCKED"), (25000, "CLEAR"), (25001, "CLEAR")):
        a.measure_column(um)
        frames()
        a.scroll.scroll_y = a.scroll.scroll_y_max
        a.window.frame.invalidate_raster()
        snap(f"column{um}", a.locations[2][1])
        check_table()
        assert a.verdict.text == verdict and f"{um / 1000:.3f} mm" in a.metric.text
    a.back()
    a.scroll.scroll_y = 0
    path = Path(__file__).resolve().parents[1] / "plants" / "workshop.json"
    a.demo.open_plant(path)
    a._mount(False, "Inspect")
    a.check_plant()
    width(380)
    snap("inspect", a.scan_building)
    a.tools.file.collapsed = False
    scroll_to(a.tools.path)
    a.tools.path.model.set_value("replace this path")
    with patch("omni.kit.clipboard.paste", return_value=f'"{path}"') as paste:
        for _ in range(2):
            click(a.tools.paste_button)
            assert a.tools.path.model.as_string == str(path)
        assert paste.call_count == 2
    a.edit_body(1, layout=True)
    keys = a.inputs.keys
    provider = acquire_input_provider()

    def key(k, event, mods=0):
        provider.buffer_keyboard_key_event(keys.keyboard, event, k, mods)
        frames(2)

    with patch.object(keys, "window", SimpleNamespace(is_focused=lambda: True)), \
            patch.object(a, "preview_target", wraps=a.preview_target) as preview:
        for count, value in enumerate(("1100", "2000"), 1):
            field = a.fields[0]
            scroll_to(field)
            click(field)
            key(K.A, E.KEY_PRESS, 2)
            key(K.A, E.KEY_RELEASE, 2)
            for digit in value:
                provider.buffer_keyboard_char_event(keys.keyboard, digit, 0)
                frames(1)
            frames()
            assert field.model.as_string == value, field.model.as_string
            for event in (E.KEY_PRESS, E.KEY_REPEAT, E.KEY_RELEASE):
                key(K.ENTER, event)
            frames()
            assert a.demo.revision == 0 and preview.call_count == count, (a.demo.revision, preview.call_count)
            assert a.frame["xyz_mm"] == (int(value), 0, 0)
    snap("edit", a.fields[2], a.apply_button)
    scroll_to(a.commit_button)
    click(a.commit_button)
    assert a.demo.revision == 1
    a.switch_mode("Measure")
    a.reset_pair()
    for i, side in [(2, "a"), (3, "b")]:
        a.set_measure_body(i, side)
    a.measure_ids()
    assert "0.000 mm" in a.metric.text and not a.overlay._last_picks
    pair("contact")
    for i, side in [(0, "a"), (1, "b")]:
        click(a.choose[side])
        assert a.tools.finder.visible and not a.tools.finder.collapsed and a.measure_side == side
        if i == 0:
            snap("finder", a.tools.find)
        a.set_measure_body(i, side)
    frames()
    click(a.measure_now)
    assert "1900.000 mm" in a.metric.text
    for n in (560, 380, 460):
        width(n)
        pair(f"gap{n}")
        click(a.undo_button)
        assert a.selected_row["verdict"] == "BLOCKED" and "100.000 L" in a.metric.text
        assert not a.overlay._last_picks
        pair(f"overlap{n}")
        # The initial view should include both bodies, even in portrait mode.
        for i in (0, 1):
            lo, hi = a._box(i)
            for xyz in product(*zip(lo, hi)):
                q = a.viewport.world_to_ndc.Transform(Gf.Vec3d(*map(float, xyz)))
                assert max(abs(q[0]), abs(q[1])) <= 1, q
        click(a.redo_button)
        assert a.selected_row["verdict"] == "CLEAR" and "1900.000 mm" in a.metric.text
    assert a.demo.revision == 7
    print("[panel] Input, finder, camera, undo and redo passed", flush=True)
