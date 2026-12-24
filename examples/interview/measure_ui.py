"""Measure selection and non-destructive display controls shared with pair detail."""
import omni.ui as ui

from plant_tools import guarded_field
from viewport_pick import Picker
import presentation as p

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
        self.draft_mode = "context"
        self.detail_mode = "isolate"
        self.opacity = .08

    def pick_button(self, side):
        name = side.upper()
        self.pick_buttons[side] = ui.Button("Pick " + name, width=70, height=26,
                                            clicked_fn=lambda: self.start_pick(side))
        self.pick_buttons[side].tooltip = "Click a visible object in the viewport to set " + name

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
        a.view.reveal_pair(a.camera_pose()[0], a._poses)
        a.refresh_view()

    def reset(self):
        self.stop_pick()
        self.draft_mode, self.detail_mode = "context", "isolate"
        self.app.view.clear_background()

    def stop_pick(self):
        self.token += 1
        self.side = None
        self.picker.enabled = False
        self.hit_ids = ()
        self.hit_buttons.clear()
        self.picking.visible = self.candidates.visible = False
        for key, btn in self.pick_buttons.items():
            btn.text = "Pick " + key.upper()

    def start_pick(self, side):
        a = self.app
        if self.side == side:
            self.stop_pick()
            return
        self.stop_pick()
        if a._detail or a._column:
            a._restore_plant()
        a.measure_side = side
        a._selection_labels()
        self.side = side
        self.picker.enabled = True
        self.pick_buttons[side].text = "Cancel"
        self.picking.visible = True
        self.include.visible = a.view.background_mode == "ghost"
        self.include_check.model.set_value(False)
        self.prompt.text = f"Click {side.upper()} in the viewport. Esc cancels. Drag to orbit as usual."
        if a.view.background_mode == "isolate":
            self.prompt.text += " Switch to Context for other objects."
        a.scroll.scroll_y = 0
        a.window.frame.invalidate_raster()

    def hits(self, ids):
        a, side = self.app, self.side
        if not side or a.mode != "Measure" or a._detail or a._column:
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
        if len(ids) == 1:
            self.choose_hit(ids[0], self.token)
            return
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
                btn.text = btn.tooltip = self.app.object_label(i)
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
        active = draft and (bool(picks) or a.located_id is not None)
        mode = "context"
        if detail:
            mode = "isolate" if a._only or a._column else self.detail_mode
        elif active:
            mode = self.draft_mode
        if draft and a.located_id is not None and a._locator_mode == "isolated":
            mode = "isolate"
        if draft and a.located_id is None and mode != "context":
            # Hidden picks stay hidden. Never isolate an empty foreground.
            if not any(a.view._subject_visible(i) for i in picks.values()):
                mode = "context"
        if detail or draft:
            a.view.set_background(mode, self.opacity, picks)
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
        self.reveal.visible = detail
        self.reveal.text = "Undo reveal" if a.view.reveal is not None else "Reveal pair"
        self.include.visible = mode == "ghost"
        return mode
