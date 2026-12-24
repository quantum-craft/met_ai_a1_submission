"""Exercise the same controls used for world-space edits in an independent Kit window."""
import numpy as np
import omni.ui as ui
import omni.kit.ui_test as ui_test
from omni.kit.ui_test.input import emulate_char_press, emulate_keyboard, emulate_mouse, MouseEventType
from carb.input import KeyboardEventType as Event, KeyboardInput as Key
from pxr import Gf


def move_checks(a, expect, shows, shot, frames, click, drive):
    c = a.inputs

    def key(k, event=Event.KEY_PRESS, mod=0):
        drive(emulate_keyboard(event, k, mod))
        frames(3)

    def press(k, mod=0):
        key(k, Event.KEY_PRESS, mod)
        key(k, Event.KEY_RELEASE, mod)

    def type_value(axis, text):
        click(a.fields[axis])
        key(Key.LEFT_CONTROL, mod=2)
        press(Key.A, 2)
        key(Key.LEFT_CONTROL, Event.KEY_RELEASE)
        drive(emulate_char_press(text))
        frames(5)
        expect("field received text", a.fields[axis].model.as_string, text)
        expect("draft cannot be committed", a.commit_button.enabled, False)
        expect("draft hides old result", a.motion_card.visible, False)

    def project(p):
        q = a.viewport.world_to_ndc.Transform(Gf.Vec3d(*map(float, p)))
        pane = a.viewport_window.frame
        return ui_test.Vec2(pane.screen_position_x + (q[0] + 1) * pane.computed_width / 2,
                            pane.screen_position_y + (1 - q[1]) * pane.computed_height / 2)

    def mouse(kind, point=None):
        drive(emulate_mouse(kind, point) if point is not None else emulate_mouse(kind))
        frames(4)

    def accept_target(xyz, path, end_count):
        expect("measured target shows result", a.motion_card.visible, True)
        expect("coordinates", c.coords.mm, xyz)
        expect("endpoint", (a.reply.status, len(a.rows)), (path, end_count))
        expect("motion target", a.frame["xyz_mm"], xyz)
        expect("released target", a._rows_snapshot is not None, True)
        for i, goal in a.demo.targets_xyz(xyz).items():
            np.testing.assert_allclose(np.asarray(a.view._ops["target", i].Get()).T, goal,
                                       rtol=0., atol=1e-12)

    a.open("move")
    a.look("Machine from above")
    frames(24)
    mouse(MouseEventType.MOVE, project(c.gizmo.handle_position("subject")))
    mouse(MouseEventType.LEFT_BUTTON_DOWN)
    mouse(MouseEventType.LEFT_BUTTON_UP)
    expect("select proxy", c.handles, True)
    shows("selection updates toolbar", a.key_label, "XYZ")
    shot("30_xyz_handles")
    for axis in ("X", "Y", "Z", "XY"):
        before = np.asarray(c.coords.mm)
        start = c.gizmo.handle_position(axis)
        offset = np.array([.22 if k in axis else 0. for k in "XYZ"])
        drive(ui_test.emulate_mouse_drag_and_drop(project(start), project(start + offset)))
        frames(8)
        delta = np.asarray(c.coords.mm) - before
        print("[app] drag", axis, "delta mm", delta, flush=True)
        np.testing.assert_allclose(delta, offset * 1000, atol=25, rtol=0)
        expect("fixed axes", np.any(delta[offset == 0] != 0), False)
        expect("release settled", (c.gizmo.dragging, a._rows_snapshot is not None), (False, True))
        expect("no auto commit", a.demo.revision, 0)
        if axis == "XY":
            shot("31_xy_drag")
        press(Key.ESCAPE)
        expect("cancel after drag", (a.frame, c.coords.um), (None, (0, 0, 0)))

    # A camera gesture or an interrupted capture must not become a move.
    at = c.gizmo.handle_position("X")
    key(Key.LEFT_ALT, mod=4)
    drive(ui_test.emulate_mouse_drag_and_drop(project(at), project(at + [.1, 0., 0.])))
    key(Key.LEFT_ALT, Event.KEY_RELEASE)
    expect("Alt camera", (a.frame, c.coords.um), (None, (0, 0, 0)))
    press(Key.F)
    frames(10)
    mouse(MouseEventType.MOVE, project(at))
    mouse(MouseEventType.LEFT_BUTTON_DOWN)
    mouse(MouseEventType.MOVE, project(at + [.10, 0., 0.]))
    expect("active drag", c.gizmo.dragging, True)
    c.interrupt()
    mouse(MouseEventType.LEFT_BUTTON_UP)
    expect("interrupt discards late release", (a.frame, a.commit_button.enabled), (None, False))

    a.key_tools.collapsed = False
    click(a.step_buttons[1])
    press(Key.RIGHT)
    expect("one micrometre", c.coords.um, (1, 0, 0))
    press(Key.LEFT)
    expect("return exactly", (c.coords.um, a.commit_button.enabled), ((0, 0, 0), False))
    press(Key.Y)
    press(Key.UP)
    expect("other arrow locked", c.coords.um, (0, 0, 0))
    key(Key.LEFT_SHIFT, mod=1)
    press(Key.LEFT, 1)
    shows("shift multiplier", a.key_label, "0.01 mm")
    key(Key.LEFT_SHIFT, Event.KEY_RELEASE)
    expect("negative Y", c.coords.um, (0, -10, 0))
    press(Key.Y)
    expect("unlock", c.coords.lock, None)
    key(Key.UP)
    key(Key.UP, Event.KEY_REPEAT)
    key(Key.UP, Event.KEY_REPEAT)
    expect("repeat pending", (c.coords.um, a.commit_button.enabled), ((0, -7, 0), False))
    key(Key.UP, Event.KEY_RELEASE)
    expect("repeat settled", (a._rows_snapshot is not None, a.commit_button.enabled), (True, True))
    press(Key.ESCAPE)
    click(a.step_buttons[10000])
    a.key_tools.collapsed = True
    press(Key.PAGE_DOWN)
    expect("page down", c.coords.um, (0, 0, -10000))
    press(Key.PAGE_UP)
    expect("page up", c.coords.um, (0, 0, 0))

    # Text controls consume Enter. Applying does not create a revision.
    type_value(0, "50000 um")
    press(Key.ENTER)
    accept_target((50., 0., 0.), "CLEAR", 0)
    expect("field enter previews", a.demo.revision, 0)
    type_value(1, "50")
    expect("draft locks rail", (a.slider.enabled, a.rail_button.enabled,
                                a.preset_buttons.enabled), (False, False, False))
    a.drag_view()
    a.preview(215.)
    frames(3)
    expect("camera preserves draft", (c.dirty, a.fields[1].model.as_string,
                                      a.commit_button.enabled), (True, "50", False))
    press(Key.ENTER)
    accept_target((50., 50., 0.), "CLEAR", 0)
    expect("slider cannot flatten XY", a.slider.enabled, False)
    a.drag_view()
    expect("off-rail mode", (c.handles, c.coords.mm), (True, (50., 50., 0.)))
    click(a.coord_button)
    expect("world origin of tool", c.coords.texts(True), ("132050.000", "75700.000", "24000.000"))
    type_value(0, "132000")
    press(Key.ENTER)
    accept_target((0., 50., 0.), "CLEAR", 0)
    expect("world preview only", a.demo.revision, 0)
    shot("32_world_xyz")
    type_value(0, "nan")
    press(Key.ENTER)
    expect("invalid retains last target", (c.coords.mm, a.commit_button.enabled), ((0., 50., 0.), False))
    shows("invalid entry", a.alert, "Invalid")
    press(Key.ESCAPE)
    type_value(2, "24010")
    press(Key.ESCAPE)
    expect("discard field only", (c.coords.um, a.demo.revision), ((0, 50000, 0), 0))
    click(a.coord_button)
    press(Key.ESCAPE)
    for z, count in ((50, 0), (-50, 2)):
        type_value(2, str(z))
        click(a.apply_button)
        accept_target((0., 0., float(z)), "REVIEW", count)
        expect("unverified stop disabled", a.commit_button.enabled, False)
        press(Key.ENTER)
        expect("review stays put", a.demo.revision, 0)
    shot("33_z_review")
    press(Key.ESCAPE)
    a.go(215.)
    a.show_row(0)
    press(Key.ENTER)
    expect("detail never commits", (a._detail, a.demo.revision), (True, 0))
    press(Key.ESCAPE)
    expect("back preserves target", (a._detail, a.frame["xyz_mm"]), (False, (215., 0., 0.)))
    a.show_row(0)
    a.go(190.)
    a.go(1000.)
    expect("old overlap gone", bool(a.stage.GetPrimAtPath("/World/Inspection")), False)
    accept_target((1000., 0., 0.), "BLOCKED", 0)
    press(Key.ENTER)
    expect("blocked does not submit", a.demo.revision, 0)
    a.go(180.)
    press(Key.ESCAPE)
    type_value(0, "50")
    press(Key.ENTER)
    key(Key.ENTER)
    key(Key.ENTER, Event.KEY_REPEAT)
    key(Key.ENTER, Event.KEY_RELEASE)
    expect("commit once", a.demo.revision, 1)
    expect("post-commit whole plant", len(a.demo.check_plant().rows), 0)
    press(Key.UP)
    press(Key.ESCAPE)
    expect("cancel restores latest", (c.coords.um, a.demo.revision), ((50000, 0, 0), 1))

    # An edit in progress cannot survive a rule change or a scenario switch.
    c.select()
    frames(8)
    at = c.gizmo.handle_position("X")
    mouse(MouseEventType.MOVE, project(at))
    mouse(MouseEventType.LEFT_BUTTON_DOWN)
    mouse(MouseEventType.MOVE, project(at + [.10, 0., 0.]))
    expect("active before policy change", c.gizmo.dragging, True)
    a.tighten_rule()
    mouse(MouseEventType.LEFT_BUTTON_UP)
    expect("late release after policy change", (a.reply.status, c.busy, a.frame,
                                               a.commit_button.enabled), ("UPDATED", False, None, False))
    key(Key.UP)
    expect("held before switch", c.busy, True)
    a.open("instrument")
    key(Key.UP, Event.KEY_RELEASE)
    expect("release after switch", (a.frame, c.busy, c.coords.um), (None, False, (0, 0, 0)))
    press(Key.W)
    expect("W activates XYZ", c.handles, True)
    click(a.xyz_button)
    for xyz in ((0., 0., -50.), (0., 0., 50.), (50., 50., 50.)):
        for field, value in zip(a.fields, xyz):
            field.model.set_value(str(value))
        click(a.apply_button)
        accept_target(xyz, "CLEAR", 0)
    shot("34_pipe_xyz")
    click(a.commit_button)
    expect("pipe revision", a.demo.revision, 1)
    np.testing.assert_allclose(a.demo.committed_xyz_mm(), xyz, atol=1e-9, rtol=0)
    a.replay()
    expect("XYZ replay", a.reply.status, "STALE")

    # A different Kit window must not submit even a valid, settled preview.
    a.go(0.)
    expect("valid pending return", a.commit_button.enabled, True)
    pending = a.frame["target_id"]
    other = ui.Window("Input test", width=150, height=80)
    with other.frame:
        probe = ui.StringField()
    frames(8)
    click(probe)
    press(Key.ENTER)
    press(Key.RIGHT)
    expect("inactive editor", (a.demo.revision, c.coords.mm, a.frame["target_id"]),
           (1, (0., 0., 0.), pending))
    a.cancel()
    other.visible = False
    frames(4)
    print("[app] MOVE CHECKS OK", flush=True)
