"""Regression check for Edit cards during Apply preview and Enter in headless Kit."""
from types import SimpleNamespace

from carb.input import KeyboardEventType, KeyboardInput, acquire_input_provider
from kit_measure import pointer


def check_preview(a, update, *, clear_x, blocked_x):
    """Use an empty and nonempty target list in the active test scene, without committing."""
    def frames(n=6):
        for _ in range(n):
            update()

    click, _, _ = pointer(frames)
    provider = acquire_input_provider()
    keys = a.inputs.keys
    revision = a.demo.revision

    def press(key, modifiers=0):
        for kind in (KeyboardEventType.KEY_PRESS, KeyboardEventType.KEY_RELEASE):
            provider.buffer_keyboard_key_event(keys.keyboard, kind, key, modifiers)
            frames(2)

    def preview(x, enter):
        field = a.fields[0]
        frames()
        if a.apply_button.screen_position_y + a.apply_button.computed_height > a.technical.screen_position_y:
            a.scroll.scroll_y += field.screen_position_y - a.scroll.screen_position_y - 12
            a.window.frame.invalidate_raster()
            frames()
        click(field)
        press(KeyboardInput.A, 2)  # Ctrl+A in this process's field.
        for digit in str(x):
            provider.buffer_keyboard_char_event(keys.keyboard, digit, 0)
            frames(2)
        assert field.model.as_string == str(x) and a.inputs.dirty
        assert not a.motion_card.visible and not a.commit_button.enabled
        if enter:
            press(KeyboardInput.ENTER)
        else:
            click(a.apply_button)
        frames()
        assert not a.inputs.dirty and a.frame["xyz_mm"] == (x, 0, 0)
        assert a.demo.revision == revision and a.motion_card.visible and a.end_tools.visible
        assert bool(a.rows) == a.list_box.visible == (x == blocked_x)
        # The card's box can itself be too short. Check its actual text,
        # the actions, and the following controls in scroll-content space.
        names = ["status_label", "reason_label", "path_label", "end_status", "progress", "commit_button"]
        if a.rows:
            names.extend(("rows_title", "rows_frame"))
        names.extend(("end_button", "end_label", "cameras"))
        bottom = a.motion_card.screen_position_y
        for name in names:
            widget = getattr(a, name)
            assert widget.visible and widget.computed_height > 0, name
            assert widget.screen_position_y >= bottom - 1, (name, bottom, widget.screen_position_y, x, enter)
            bottom = widget.screen_position_y + widget.computed_height
        assert a.scroll.screen_position_y + a.scroll.computed_height <= a.technical.screen_position_y + 1

    # The headless process has no native focus. Simulate focus only for
    # its keyboard guard, leaving the user's window and input devices alone.
    window = keys.window
    try:
        keys.window = SimpleNamespace(is_focused=lambda: True)
        for enter in (False, True):
            for x in (clear_x, blocked_x, clear_x):
                preview(x, enter)
            a.cancel()
    finally:
        keys.window = window
    print("[preview]", a.mode, "Apply and Enter, card, commit, list and cameras passed", flush=True)
