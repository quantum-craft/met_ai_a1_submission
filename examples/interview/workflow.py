"""Shared selection and view state. No camera operation queries the collision engine."""
from fabclash.fab import CLASS_NAMES
from floors import floor_label


def building_key(demo):
    """An imported path may be overwritten. Only identical input at that path is a reload."""
    sc = demo.scenario
    if sc.external:
        return sc.source, sc.plant._source
    return sc.design


class Workflow:
    def init_workflow(self):
        self._building = self.located_id = self._locator_camera = None
        self._sync_ids = False
        self.measure_side = "a"
        self.measure_picks = {"a": None, "b": None}

    def object_label(self, i):
        model = self.demo.scenario.model
        if i is None:
            return "Not chosen"
        if not 0 <= i < len(model):
            return f"#{i} unknown"
        name = model.tag[i]
        if len(name) > 38:
            name = name[:25] + "..." + name[-10:]
        return f"#{i} {name} / {CLASS_NAMES[model.cls[i]]} / {floor_label(model, model.floor[i])}"

    @property
    def pair_ready(self):
        a, b = self.measure_picks.values()
        n = len(self.demo.scenario.model)
        return all(i is not None and 0 <= i < n for i in (a, b)) and a != b

    def _set_pair(self, a=None, b=None):
        self._sync_ids = True
        try:
            self.id_a.model.set_value(-1 if a is None else a)
            self.id_b.model.set_value(-1 if b is None else b)
        finally:
            self._sync_ids = False
        self.measure_draft()

    def measure_draft(self, _model=None):
        if self._sync_ids or self.demo.scenario is None:
            return
        a, b = (f.model.as_int for f in (self.id_a, self.id_b))
        self.measure_picks.update(a=None if a == -1 else a, b=None if b == -1 else b)
        if a == b and a != -1:
            # Keep the typed value editable, but never bind a repeated object.
            self.measure_picks["b" if _model is not self.id_a.model else "a"] = None
        if self.mode == "Measure" and self._detail and not self._column and self.selected_row:
            if (a, b) != (self.selected_row["a"], self.selected_row["b"]):
                self._leave_detail(restore=True)
        if self.mode == "Measure" and not self._column:
            if None in self.measure_picks.values():
                self.measure_side = "a" if self.measure_picks["a"] is None else "b"
        self.refresh_view()

    def _selection_labels(self):
        for key, i in self.measure_picks.items():
            self.measure_labels[key].text = self.object_label(i)
            if i is not None and 0 <= i < len(self.demo.scenario.model):
                self.measure_labels[key].tooltip = self.demo.scenario.model.tag[i]
            else:
                self.measure_labels[key].tooltip = ""
            self.choose[key].tooltip = ("Choose " if i is None else "Change ") + key.upper() + " by name, role or ID"
        self.measure_now.enabled = self.pair_ready
        self.swap_button.enabled = self.pair_ready
        if len(self.demo.scenario.model) < 2:
            hint = "Measuring a pair requires at least two objects."
        elif self.id_a.model.as_int != -1 and self.id_a.model.as_int == self.id_b.model.as_int:
            hint = "Choose two different objects in this plant."
        elif self.pair_ready:
            hint = "Committed pair" if self._detail and not self._column else "Ready. Press Measure pair."
        elif None not in self.measure_picks.values():
            hint = "Choose two different objects in this plant."
        else:
            hint = ("Find object A or pick in the viewport." if self.measure_side == "a" else
                    "Find object B, pick it, or find nearest.")
        self.measure_hint.text = hint
        self.tools.update_selection()
        self.paint_picks()

    def paint_picks(self):
        marks = []
        if self.mode == "Measure" and not self._column and not (self._detail and self._only):
            model = self.demo.scenario.model
            for side, i in self.measure_picks.items():
                if i is None or not 0 <= i < len(model):
                    continue
                # Do not draw a floating label for a hidden floor or volume.
                if not self._detail and not self.view.visible_body(i):
                    continue
                name = model.tag[i]
                tag = name if len(name) <= 20 else name[:17] + "..."
                point = self.view.body_center(i)
                if self._detail and self.selected_row and self.selected_row["complete"]:
                    row = self.selected_row
                    # A shared contact or overlap has one callout. The panel
                    # already identifies both objects and their colours.
                    if row.get("regions") and self._show_overlap or row.get("point_kind") == "contact":
                        continue
                    if row.get(f"p{side}_m") is not None:
                        point = tuple(row[f"p{side}_m"])
                    tag = ""
                marks.append((side, i, tag, point))
        if self.located_id is not None:
            i = self.located_id
            side = next((side.upper() for side, j, *_ in marks if j == i), "")
            label = self.object_label(i).replace(" / ", "\n", 1)
            self.overlay.marker(self.view.body_center(i), f"{side}  {label}" if side else label)
            marks = [mark for mark in marks if mark[1] != i]
        self.overlay.picks(marks)

    def choose_side(self, side):
        self.measure_ui.stop_pick()
        self._restore_plant()
        self.measure_side = side
        self.tools.finder.collapsed = False
        self.scroll.scroll_y = 0
        self.alert.text = self.backend_error
        self._selection_labels()

    def set_measure_body(self, i, side):
        if not 0 <= i < len(self.demo.scenario.model):
            return
        other = "b" if side == "a" else "a"
        if self.mode == "Measure" and i == self.measure_picks[other]:
            self.alert.text = f"Already chosen as {other.upper()}. Choose a different object or swap."
            return
        if self.mode != "Measure":
            self._restore_plant()
            self.cancel()
            self._set_pair()
            self._mode("Measure")
        elif self._column:
            self._restore_plant()
        self.measure_ui.stop_pick()
        self.measure_side = other
        picks = dict(self.measure_picks)
        picks[side] = i
        self._set_pair(**picks)
        self.tools.finder.collapsed = self.pair_ready
        self.alert.text = self.backend_error
        if self.pair_ready:
            self.scroll.scroll_y = 0
            self.window.frame.invalidate_raster()

    def reset_pair(self):
        self.choose_side("a")
        self._set_pair()
        self.advanced_ids.collapsed = True

    def swap_pair(self):
        self.measure_ui.stop_pick()
        if self.pair_ready:
            self._restore_plant()
            self._set_pair(self.measure_picks["b"], self.measure_picks["a"])

    def refresh_view(self):
        self.floor_controls.refresh()
        background = self.measure_ui.sync()
        self.batch.refresh()
        self.compare_ui.sync()
        self.sync_history()
        self.return_view.visible = self.located_id is not None
        r = self.selected_row
        if self._column:
            text = "Standalone example / plant unchanged"
        elif self.located_id is not None:
            text = f"Viewing {self.object_label(self.located_id)}"
            if self._locator_mode == "isolated":
                text += " / Isolated"
            elif self._locator_mode == "cut":
                text += f" / Temporary cut at {self.view.cut_height:.8g} m"
        elif self._detail and r:
            mode = "Overlap only" if self._only else background.title()
            floors = [floor_label(self.demo.scenario.model, r.get(k)) for k in ("floor_a", "floor_b")]
            text = f"{mode} / {r['pose_kind']} / A {floors[0]} / B {floors[1]}"
        elif self.placing:
            phase = {None: "Editing", "before": "Original", "after": "Proposal"}[self.compare_ui.side]
            text = f"{phase} / {self.object_label(self.demo.scenario.anchor)} / {background.title()}"
        else:
            text = "Plant view"
        if (not self._column and not self._isolate and not (self._detail and self._only)
                and not (self.located_id is not None and self._locator_mode != "context")):
            text += " / " + self.floor_controls.label
        if self.mode == "Measure" and not self._detail and background != "context":
            text += " / " + background.title()
        if self.view.reveal is not None:
            text += f" / Reveal below {self.view.reveal[0]:.6g} m + front cut"
        self.view_status.text = text
        self.view_status.tooltip = text
        self._selection_labels()

    def locate_object(self, i):
        if self.inputs.busy or self.inputs.dirty or self._comparison or self._column:
            return
        if self.placing and self.frame:
            self.alert.text = "Finish or cancel the preview before locating another object."
            return
        self.measure_ui.stop_pick()
        if self.located_id is None:
            self._leave_detail(restore=True)
            self._locator_camera = self.camera_pose()
        w, h = self.viewport.resolution
        eye, target, mode = self.view.locate(
            i, aspect=w / h if w and h else 1., fov_ratio=self._aperture / self._focal)
        self.located_id, self._locator_mode = i, mode
        self.overlay.clear()
        self.overlay.rail_visible(False)
        self.inputs.gizmo.clear()
        self.alert.text = self.backend_error
        self._camera(eye, target)
        self.refresh_view()

    def return_from_locator(self):
        if self.located_id is None:
            return
        self.view.clear_locator()
        self.overlay.clear()
        self.located_id = None
        self._camera(*self._locator_camera)
        self._locator_camera = None
        self.inputs.paint()
        self.refresh_view()

    def set_cut(self, z):
        self.measure_ui.stop_pick()
        self.return_from_locator()
        self.view.cut_above(z)
        self.refresh_view()

    def show_outside(self):
        self._leave_detail()
        self.view.cut_above(None)
        self.floor_controls.restore(None)
        self.refresh_view()
        if len(self.demo.scenario.model):
            self._camera(*self.frame_plant())

    def show_floor(self, ids, cut, label):
        self._leave_detail()
        self.set_cut(cut)
        if ids is not None:
            self._camera(*self.frame_plant(ids, direction=(.15, -.48, 1.)))
        # A manual cut keeps the user's camera. Only the visibility changes.

