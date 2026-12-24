"""Input state for the active subject. Only the App can request a transaction."""
from __future__ import annotations

import carb.input
from carb.eventdispatcher import get_eventdispatcher
import numpy as np
import omni.appwindow
import omni.kit.app
import omni.ui as ui

from coordinates import Coordinates
from gizmo import Gizmo


def style(button, active):
    button.style = {"background_color": 0xFF77602B if active else 0xFF443934}


class MoveControls:
    def __init__(self, app):
        self.app = app
        self.gizmo = Gizmo(app.viewport_window, self.begin, self.drag, self.finish,
                           self.warn, self.select)
        self.coords = Coordinates((0., 0., 0.))
        self._writing = self.dirty = self.world = self.handles = False
        self.field = None
        self._anchor = self.axis = None
        self.keys = Keyboard(self)

    def reset(self):
        self.keys.reset()
        self.gizmo.clear()
        self._anchor = self.axis = self.field = None
        self.dirty = self.world = self.handles = False
        self.coords = Coordinates(self.app.demo.home_xyz_mm())

    def warn(self, message):
        self.app.alert.text = message

    def begin_field(self, model):
        self.field = model
        self.keys.release_all()

    def end_field(self, model):
        if self.field is model:
            self.field = None

    def edited(self, _):
        if self._writing or not self.app.placing:
            return
        self.keys.preview_requested = False
        if self.dirty:
            # The draft already owns the form. Do not rebuild other
            # controls (and potentially shift focus) for every character.
            return
        self.dirty = True
        self.app.measure_ui.stop_pick()
        self.app.measure_ui.pick_buttons["edit"].enabled = False
        self.app.compare_ui.sync()
        self.app.sync_history()
        self.app.commit_button.enabled = False
        self.app.end_button.enabled = False
        self.app.cancel_button.enabled = True
        self.app.rail_button.enabled = self.app.slider.enabled = False
        self.app.preset_buttons.enabled = False
        # Do not display a green result for coordinates still being typed.
        self.app.motion_card.visible = self.app.end_tools.visible = self.app.list_box.visible = False
        self.app.overlay.rail_visible(False)
        self.app.coord_note.text = "Draft only. Apply or Enter to preview. Esc to discard."
        self.warn("Draft. Apply to check these coordinates.")

    def _blur(self):
        self.field = None
        for field in self.app.fields:
            field.focus_keyboard(False)

    def fields_from_target(self):
        a = self.app
        self.keys.preview_requested = False
        self._writing = True
        try:
            for field, value in zip(a.fields, self.coords.texts(self.world)):
                if field.model.as_string != value:
                    field.model.set_value(value)
        finally:
            self._writing = False
        if self.dirty:
            a.motion_card.visible = a.end_tools.visible = not a._detail
            a.list_box.visible = bool(a.rows) and not a._detail
        self.dirty = False
        a.preset_buttons.enabled = True
        a.end_button.enabled = bool(a.demo.scenario.subject)
        a.coord_button.text = "World (mm)" if self.world else "Offset (mm)"
        a.coord_note.text = ("World origin" if self.world else "Offset from home") + "    /    Enter previews"

    def discard(self):
        self._blur()
        self.sync()
        self.warn(self.app.backend_error)
        self.app.commit_button.enabled = self.app._can_commit()
        self.app.cancel_button.enabled = bool(self.app.reply)
        self.app.refresh_view()

    def switch_units(self):
        if self.dirty:
            self.warn("Apply or discard the draft before switching coordinates.")
            return
        self.world = not self.world
        self.fields_from_target()

    def apply(self):
        if not self.app.placing or self.busy or self.app.compare_ui.side:
            return
        try:
            self.coords.parse([f.model.as_string for f in self.app.fields], self.world)
        except ValueError as error:
            self.dirty = True
            self.app.commit_button.enabled = self.app.end_button.enabled = False
            self.warn(f"Invalid input    /    {error}.   Esc to discard.")
            return
        self._blur()
        self.app.preview_target()
        self.app._settle()
        self.app.frame_edit()

    def set_step(self, um):
        self.coords.step_um = um
        self.hints()

    def hints(self):
        a, c = self.app, self.coords
        step = c.step_um * (10 if self.keys.shift else 1) / 1000
        direction = f"Lock {c.lock}    Left / Right" if c.lock else "Arrows XY    PgUp/Dn Z"
        tool = "XYZ" if self.handles else "Rail"
        a.key_label.text = f"{tool}   /   Step {step:g} mm   /   {direction}"
        for axis, button in a.lock_buttons.items():
            style(button, c.lock == axis)
        for um, button in a.step_buttons.items():
            style(button, um == c.step_um)
        style(a.xyz_button, self.handles)
        style(a.rail_button, not self.handles)

    def lock(self, axis):
        if self.busy or self.dirty:
            return
        self.coords.toggle(axis)
        if not self.handles:
            self.select()
        else:
            self.hints()
            self.paint()

    @property
    def busy(self):
        a = self.app
        return bool(self.keys.held or self.gizmo.dragging or a.overlay.dragging or a._editing)

    def rail_value(self):
        return self.coords.rail_mm(self.app.demo.scenario.axis, self.app.slider.max)

    def sync(self):
        a = self.app
        if not a.placing:
            return
        self.fields_from_target()
        mm = self.rail_value()
        if mm is None:
            self.handles = True
        a.rail_button.enabled = a.slider.visible = a.slider.enabled = mm is not None and not a.free_edit
        a.off_rail_label.visible = mm is None and not a.free_edit
        if mm is not None and not a.free_edit:
            if not a._editing:
                a._set_slider(mm)
            a.overlay.handle(mm / 1000, f"{mm:.3f} mm")
        self.hints()
        self.paint()

    def geometry(self):
        lo, hi = self.app.primary_box
        offset = np.asarray(self.coords.mm) / 1000
        return (lo + hi) * .5 + offset, lo + offset, hi + offset, .78 * max(hi - lo)

    def paint(self):
        a = self.app
        active = (a.placing and not a._detail and a.located_id is None and bool(a.demo.scenario.subject)
                  and not a.compare_ui.side and not a.measure_ui.side)
        a.overlay.rail_visible(active and not self.handles and not self.dirty)
        if not active:
            self.gizmo.clear()
            return
        self.gizmo.refresh(*self.geometry(), locked=self.coords.lock, selected=self.handles)
        sc = a.demo.scenario
        drag = f"   /   {self.axis} drag" if self.axis else ""
        label = "Rail presets" if a.preset_buttons.visible else "XYZ offset"
        a.offset_label.text = f"#{sc.anchor}    {len(a.demo.members())} linked    /    {label} (mm){drag}"

    def select(self):
        a = self.app
        if not a.placing or self.busy or a.compare_ui.side or a.measure_ui.side:
            return
        a._leave_detail(restore=True)
        self.handles = True
        if self.dirty:
            self.hints()
            self.paint()
        else:
            self.sync()
        self.focus()

    def use_rail(self):
        if self.rail_value() is None or self.busy or self.dirty:
            return
        self.handles = False
        self.coords.lock = None
        self.app.drag_view()
        self.sync()

    def focus(self):
        a = self.app
        if a.selected_row is not None:
            a.focus()
        elif a.placing:
            center, _, _, length = self.geometry()
            a.set_cut(a.primary_box[1][2] + 1. + self.coords.mm[2] / 1000)
            eye = a.edit_eye if a.edit_eye is not None else np.array([1.2, -1.8, 1.35])
            if a.free_edit:
                a._camera(*a.frame_plant(a.demo.scenario.anchor, poses=a.demo.targets_xyz(self.coords.mm),
                                          direction=eye, avoid_blockers=True))
            else:
                a._camera(center + eye * length * (1.45 if a.free_edit else 1.), center)

    def begin(self, axis):
        if (self.dirty or self.keys.held or self.app._editing or self.app.overlay.dragging
                or not self.handles or not self.app.placing or self.app._detail
                or self.app.compare_ui.side or self.app.measure_ui.side
                or (self.coords.lock and self.coords.lock != axis)):
            return False
        self.axis = axis
        self._anchor = np.asarray(self.coords.mm)
        self.app.commit_button.enabled = False
        self.warn(self.app.backend_error)
        return True

    def drag(self, delta_m):
        if self._anchor is None:
            return
        before = self.coords.um
        try:
            self.coords.set_mm(self._anchor + np.asarray(delta_m) * 1000)
        except ValueError as error:
            self.warn(str(error))
            return
        if before != self.coords.um:
            self.app.preview_target()

    def finish(self):
        if self._anchor is None:
            return
        self.axis = self._anchor = None
        self.paint()
        self.app._settle()

    def cancel(self):
        self.keys.reset()
        self.gizmo.cancel_drag()
        self._anchor = self.axis = None
        self._blur()
        self.coords.set_mm(self.app.demo.committed_xyz_mm())
        self.sync()

    def interrupt(self):
        if self.busy or self._anchor is not None:
            self.app.cancel()
            self.warn("Input interrupted. Preview cancelled. No changes committed.")
        self.keys.reset()
        self.hints()


class Keyboard:
    """Only handle movement keys in the focused editor or viewport.

    Keep the physical release independent of repeats. If focus or a release
    is lost, cancel instead of inferring permission from the last event.
    """

    NAV = ("LEFT", "RIGHT", "DOWN", "UP", "PAGE_UP", "PAGE_DOWN")
    ENTER = ("ENTER", "NUMPAD_ENTER")

    def __init__(self, controls):
        self.c = controls
        self.reset()

    def reset(self):
        self.shift = False
        self.held = set()
        self._missing = 0
        self._enter_down = False
        self._field_action = None
        self.preview_requested = False

    def request_preview(self):
        # A button click runs inside Kit's layout pass. Showing the result
        # there can leave Commit and Cameras at the old (empty) card offsets.
        # Consume the click on the next update, outside the widget traversal.
        self.preview_requested = True

    def install(self):
        self.window = omni.appwindow.get_default_app_window()
        self.keyboard = self.window.get_keyboard()
        self.mouse = self.window.get_mouse()
        self.input = carb.input.acquire_input_interface()
        self.c.app.window.set_key_pressed_fn(self.field_key)
        self.subscription = self.input.subscribe_to_input_events(self.event, order=0)
        self.updates = get_eventdispatcher().observe_event(
            0, omni.kit.app.GLOBAL_EVENT_UPDATE, self.watch, observer_name="fabclash input guard")

    def close(self):
        self.updates = None
        self.input.unsubscribe_to_input_events(self.subscription)

    def focused(self):
        a = self.c.app
        return self.window.is_focused() and (a.window.focused or a.viewport_window.focused)

    def field_key(self, code, modifiers, down):
        # Kit consumes the press in text fields. Only the release may reach
        # the general input stream. Wait for the native field to finish before
        # reading the model or restoring the previous three values.
        if not self.c.app.placing or not down or self.c.field is None or not self.focused():
            return
        if not any(self.c.field is f.model for f in self.c.app.fields):
            return
        if not modifiers & ui.AbstractField.FLAG_WANT_CAPTURE_KEYBOARD or modifiers & (2 | 4 | 8):
            return
        k = carb.input.KeyboardInput
        if code in (int(k.ENTER), int(k.NUMPAD_ENTER)):
            if not self._enter_down:
                self._enter_down = True
                self._field_action = self.c.apply
        elif code == int(k.ESCAPE):
            self._field_action = self.c.discard

    def watch(self, _event):
        c = self.c
        preview, self.preview_requested = self.preview_requested, False
        # A mouse grab can start before Kit transfers focus to its dock.
        # Native focus loss always cancels, including during that transfer.
        dragging = c.gizmo.dragging or c.app.overlay.dragging or c.app._editing
        if not self.window.is_focused() or (not dragging and not self.focused()):
            if c.busy or self.shift or self._enter_down or self._field_action:
                c.interrupt()
            return
        if self._field_action and c.field is None:
            action, self._field_action = self._field_action, None
            action()
        elif preview and self._field_action is None:
            c.apply()
        held = any(not self.input.get_keyboard_value(self.keyboard, getattr(carb.input.KeyboardInput, key))
                   for key in self.held)
        if dragging:
            value = self.input.get_mouse_value
            if (value(self.mouse, carb.input.MouseInput.MIDDLE_BUTTON)
                    or value(self.mouse, carb.input.MouseInput.RIGHT_BUTTON)):
                c.interrupt()
                return
            held |= not self.focused() or not value(self.mouse, carb.input.MouseInput.LEFT_BUTTON)
        self._missing = self._missing + 1 if held else 0
        if self._missing > 2:
            c.interrupt()

    def release_all(self):
        if self.held:
            self.held.clear()
            self.c.app._settle()

    def event(self, raw):
        if raw.deviceType != carb.input.DeviceType.KEYBOARD:
            return True
        ev = raw.event
        kind = ev.type.name
        if kind == "CHAR":
            return True
        key = ev.input.name
        mods = ev.modifiers
        c, a = self.c, self.c.app
        release = kind == "KEY_RELEASE"
        first = kind == "KEY_PRESS"
        if release and key in self.ENTER:
            self._enter_down = False
        if not self.focused():
            return True
        # A held paste shortcut must not append the clipboard repeatedly.
        # Never filter CHAR events: repeated digits such as 2000 are valid.
        if c.field is not None and kind == "KEY_REPEAT" and key == "V" and mods & 2:
            return False
        if key in ("LEFT_SHIFT", "RIGHT_SHIFT"):
            self.shift = not release
            c.hints()
            return True
        if key in ("LEFT_ALT", "RIGHT_ALT", "LEFT_CONTROL", "RIGHT_CONTROL") and first and c.busy:
            c.interrupt()
        if release:
            if key in self.held:
                self.held.remove(key)
                if not self.held:
                    a._settle()
                return False
            return True
        # Native text editing retains its own Ctrl+Z/Y. Never auto-repeat a history step.
        if (c.field is None and (mods & 15) in (2, 3) and key in ("Z", "Y")
                and (a.demo.can_undo or a.demo.can_redo)):
            if first:
                a.history_step("redo" if key == "Y" or mods & 1 else "undo")
            return False
        if mods & (2 | 4 | 8):  # Leave other Ctrl, Alt and Super shortcuts to Kit.
            return True
        if c.field is not None and (not a.placing or all(c.field is not f.model for f in a.fields)):
            return True
        if a.placing and (c.field is not None or c.dirty):
            if key in self.ENTER:
                if first and not self._enter_down and self._field_action is None:
                    self._enter_down = True
                    self.request_preview()
                return False
            if key == "ESCAPE":
                if first:
                    c.discard()
                return False
            return True
        if key == "ESCAPE" and a.measure_ui.side:
            if first:
                a.measure_ui.stop_pick()
            return False
        if a.measure_ui.side == "edit":
            return True
        if a.compare_ui.side:
            if first and key == "ESCAPE":
                a.compare_ui.reset()
            return key != "ESCAPE" and key not in self.ENTER
        if a.located_id is not None:
            if first and key == "ESCAPE":
                a.return_from_locator()
            elif first and key == "F":
                a.locate_object(a.located_id)
            return key not in ("ESCAPE", "F")
        if key == "F" and (a.selected_row or a.placing) and not c.busy:
            if first:
                c.focus()
            return False
        if a._detail:
            if key in ("LEFT", "RIGHT") and a.region_bar.visible:
                if first:
                    a.next_region(-1 if key == "LEFT" else 1)
                return False
            if key == "ESCAPE" and first:
                a.back()
                return False
            return True
        if not a.placing:
            return True
        if key == "ESCAPE":
            if first:
                a.cancel()
            return False
        if c.gizmo.dragging or a.overlay.dragging or a._editing:
            return True
        if key in self.ENTER:
            if first and not self._enter_down:
                self._enter_down = True
                a.commit()
            return False
        if key == "W" and not c.busy:
            mouse = self.input.get_mouse_value
            if any(mouse(self.mouse, b) for b in (carb.input.MouseInput.RIGHT_BUTTON,
                                                  carb.input.MouseInput.MIDDLE_BUTTON)):
                return True
            if first:
                c.select()
            return False
        if key in ("X", "Y", "Z"):
            if first:
                c.lock(key)
            return False
        if key not in self.NAV or (not first and key not in self.held):
            return True
        try:
            if c.coords.nudge(key, shift=self.shift or bool(mods & 1)):
                self.held.add(key)
                a.preview_target()
        except ValueError as exc:
            c.warn(str(exc))
        return False
