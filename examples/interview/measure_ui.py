"""Measure selection and non-destructive display controls shared with pair detail."""
import omni.ui as ui

from plant_tools import guarded_field
from viewport_pick import Picker
import presentation as p
import repairs

MODES = ("isolate", "ghost", "context")


class MeasureUI:
    def __init__(self, app):
        self.app = app
        self._sync = False
        self.side = None
        self.token = 0
        self.hit_ids = ()
        self.picker = Picker(app, self.hits)
        self.pick_buttons = {}
        self.hit_buttons = {}
        self.edit_mode = "context"
        self.draft_mode = "context"
        self.detail_mode = "isolate"
        self.opacity = .08

    def pick_button(self, side):
        name = side.upper()
        self.pick_buttons[side] = ui.Button("Pick " + name, width=70, height=26,
                                            clicked_fn=lambda: self.start_pick(side))
        self.pick_buttons[side].tooltip = "Click a visible object in the viewport to set " + name

    def edit_pick_button(self):
        b = self.pick_buttons["edit"] = ui.Button("Pick to edit", height=26,
                                                  clicked_fn=lambda: self.start_pick("edit"))
        b.tooltip = "Click in the viewport, then choose a movable object. Esc cancels."

    def pick_controls(self):
        self.picking = ui.VStack(height=0, spacing=3, visible=False)
        with self.picking:
            self.prompt = ui.Label("", height=0, word_wrap=True, style={"color": p.GOLD})
            self.include = ui.HStack(height=22, spacing=4)
            with self.include:
                self.include_check = ui.CheckBox(width=18)
                ui.Label("Allow picks on the Ghost background")
            self.candidates = ui.VStack(height=0, spacing=3, visible=False)
            # Kit forbids clearing the active container inside a click handler.
            with self.candidates:
                self.hit_slots = [ui.Button("", height=24) for _ in range(4)]
                self.hit_pager = ui.HStack(height=24, spacing=4)
                with self.hit_pager:
                    self.hit_prev = ui.Button("Prev")
                    self.hit_next = ui.Button("Next")

    def build_display(self, nav):
        with nav:
            self.menu = ui.ComboBox(0, "Isolate", "Ghost", "Context")
            self.menu.tooltip = "Background visibility. Does not change geometry or measurements."
            self.index = self.menu.model.get_item_value_model()
            self.index.add_value_changed_fn(self.change_mode)
        self.fade = ui.HStack(height=23, spacing=5, visible=False)
        with self.fade:
            ui.Label("Opacity (%)", width=80, style={"font_size": 13})
            self.opacity_control = guarded_field(self.app, ui.IntSlider(min=0, max=100, format="%d%%"))
            self.opacity_control.model.set_value(8)
            self.opacity_control.model.add_value_changed_fn(self.change_opacity)
            self.reveal = ui.Button("Reveal pair", width=104, clicked_fn=self.reveal_pair)
            self.reveal.tooltip = "Temporarily hide objects above or in front of this pair. Click again to undo."

    def reveal_pair(self):
        a = self.app
        if a.placing and not a._detail:
            poses = a.demo.targets_xyz(a.frame["xyz_mm"]) if a.frame else None
            a.view.reveal_edit(a.camera_pose()[0], poses)
        else:
            a.view.reveal_pair(a.camera_pose()[0], a._poses)
        a.refresh_view()

    def reset(self, *, keep_edit=False):
        self.stop_pick()
        if not keep_edit:
            self.edit_mode = "context"
        self.draft_mode, self.detail_mode = "context", "isolate"
        self.app.view.clear_background()

    def stop_pick(self):
        editing = self.side == "edit"
        self.token += 1
        self.side = None
        self.picker.enabled = False
        self.hit_ids = ()
        self.hit_buttons.clear()
        self.picking.visible = self.candidates.visible = False
        for key, btn in self.pick_buttons.items():
            btn.text = "Pick to edit" if key == "edit" else "Pick " + key.upper()
        if editing:
            self.app.inputs.paint()
            self.app.sync_history()

    def start_pick(self, side):
        a = self.app
        if self.side == side:
            self.stop_pick()
            return
        self.stop_pick()
        if side == "edit":
            if not self.can_pick_edit():
                a.alert.text = "Finish or cancel the current preview before picking another object."
                return
        else:
            if a._detail or a._column:
                a._restore_plant()
            a.measure_side = side
            a._selection_labels()
        self.side = side
        if side == "edit":
            a.inputs.paint()
            a.sync_history()
        self.picker.enabled = True
        self.pick_buttons[side].text = "Cancel"
        self.picking.visible = True
        self.include.visible = a.view.background_mode == "ghost"
        self.include_check.model.set_value(False)
        target = "an object" if side == "edit" else side.upper()
        self.prompt.text = f"Click {target} in the viewport. Esc cancels. Drag to orbit as usual."
        if a.view.background_mode == "isolate":
            self.prompt.text += " Switch to Context for other objects."
        a.scroll.scroll_y = 0
        a.window.frame.invalidate_raster()

    def can_pick_edit(self):
        a = self.app
        return ((a.placing or a.mode == "Pick") and not a._detail and not a.frame
                and not a.inputs.busy and not a.inputs.dirty)

    def hits(self, ids):
        a, side = self.app, self.side
        if not side or a._detail or a._column:
            return
        if not (self.can_pick_edit() if side == "edit" else a.mode == "Measure"):
            return
        self.token += 1
        self.hit_buttons.clear()
        self.candidates.visible = False
        if a.view.background_mode == "ghost" and not self.include_check.model.as_bool:
            ids = [i for i in ids if a.view.visible_body(i, include_background=False)]
        self.hit_ids = tuple(ids)
        if not ids:
            self.prompt.text = "No selectable object. Try again or Esc to cancel."
            if a.view.background_mode == "ghost":
                self.prompt.text += " Enable background picks to select faded objects."
            return
        if side == "edit":
            self.prompt.text = "Front to back. Choose an editable object or click again."
        elif len(ids) == 1:
            self.choose_hit(ids[0], self.token)
            return
        else:
            self.prompt.text = f"{len(ids)} objects along the ray, front to back. Choose {side.upper()}."
        self.list_hits(ids, self.token, 0)

    def list_hits(self, ids, token, start):
        if token != self.token:
            return
        self.hit_buttons.clear()
        self.candidates.visible = True
        page = ids[start:start+4]
        for k, btn in enumerate(self.hit_slots):
            btn.visible = k < len(page)
            if btn.visible:
                i = page[k]
                text = self.app.object_label(i)
                btn.enabled = True
                btn.tooltip = text
                if self.side == "edit":
                    pick = repairs.choice(self.app.demo, i)
                    prefix = {"move": "Edit", "restore": "Use Inspect", "fixed": "Fixed"}[pick.kind]
                    text = f"{prefix}   /   {text}"
                    btn.tooltip = (text + "   " + pick.note).rstrip()
                    btn.enabled = pick.kind == "move"
                    if len(ids) == 1 and not btn.enabled:
                        self.prompt.text = pick.note + " Click again or Esc to cancel."
                btn.text = text
                btn.set_clicked_fn(lambda j=i: self.choose_hit(j, token))
                self.hit_buttons[i] = btn
        self.hit_pager.visible = len(ids) > 4
        self.hit_prev.enabled = start > 0
        self.hit_next.enabled = start + 4 < len(ids)
        self.hit_prev.set_clicked_fn(lambda: self.list_hits(ids, token, start-4))
        self.hit_next.set_clicked_fn(lambda: self.list_hits(ids, token, start+4))

    def choose_hit(self, i, token):
        if self.token != token or self.side is None or i not in self.hit_ids:
            return
        a = self.app
        if not self.picker.current or not a.view.visible_body(i, include_background=self.include_check.model.as_bool):
            self.prompt.text = "Visibility changed. Click again."
            return
        if self.side == "edit":
            if self.can_pick_edit() and repairs.choice(a.demo, i).kind == "move":
                self.stop_pick()
                a.edit_body(i)
            return
        other = "b" if self.side == "a" else "a"
        if i == a.measure_picks[other]:
            self.prompt.text = f"Already chosen as {other.upper()}. Pick another object."
            return
        a.set_measure_body(i, self.side)

    def change_mode(self, model):
        if not self._sync:
            self.set_mode(MODES[model.as_int])

    def change_opacity(self, model):
        self.opacity = model.as_int / 100.
        self.app.refresh_view()

    def set_mode(self, mode):
        a = self.app
        if a._column or (a._detail and a._only):
            return
        if a._detail:
            self.detail_mode = mode
        elif a.placing:
            self.edit_mode = mode
            if a.located_id is not None and a._locator_mode == "isolated":
                a._locator_mode = "context"
        else:
            self.draft_mode = mode
            if a.located_id is not None and a._locator_mode == "isolated":
                a._locator_mode = "context"
            if mode == "ghost":
                self.detail_mode = mode
        a.refresh_view()
        if self.side:
            self.start_again()

    def start_again(self):
        side = self.side
        self.stop_pick()
        self.start_pick(side)

    def sync(self):
        """Apply appearance alone, without reloading the pair or moving the camera."""
        a = self.app
        detail = a._detail
        draft = a.mode == "Measure" and not detail and not a._column
        picks = {k: i for k, i in a.measure_picks.items()
                 if draft and i is not None and 0 <= i < len(a.demo.scenario.model)}
        editing = a.placing and not detail
        active = editing or (draft and (bool(picks) or a.located_id is not None))
        mode = "context"
        if detail:
            mode = "isolate" if a._only or a._column else self.detail_mode
        elif editing:
            mode = self.edit_mode
        elif active:
            mode = self.draft_mode
        if (draft or editing) and a.located_id is not None and a._locator_mode == "isolated":
            mode = "isolate"
        if draft and a.located_id is None and mode != "context":
            # Hidden picks stay hidden. Never isolate an empty foreground.
            if not any(a.view._subject_visible(i) for i in picks.values()):
                mode = "context"
        if detail or draft or editing:
            a.view.set_background(mode, self.opacity, picks)
        button = self.pick_buttons["edit"]
        button.visible = editing or a.mode == "Pick"
        button.enabled = self.can_pick_edit()
        a._isolate = mode == "isolate"
        a.view_caption.visible = not detail
        self._sync = True
        try:
            self.index.set_value(MODES.index(mode))
        finally:
            self._sync = False
        a.detail_box.visible = bool(active or detail)
        a.back_button.visible = a.focus_button.visible = detail
        self.menu.visible = not a._column
        self.menu.enabled = not (detail and a._only)
        self.fade.visible = mode == "ghost"
        self.reveal.visible = detail or (editing and a.located_id is None)
        self.reveal.text = ("Undo reveal" if a.view.reveal is not None else
                            "Reveal edit" if editing else "Reveal pair")
        self.reveal.tooltip = "Temporarily hide objects above or in front of the selection. Click again to undo."
        self.include.visible = mode == "ghost"
        return mode
