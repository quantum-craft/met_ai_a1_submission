"""View-only controls shared by the plant, measurement and edit panels."""
import omni.ui as ui

from floors import catalogue, manual_height, slider_height
from plant_tools import guarded_field


class FloorControls:
    def __init__(self, app):
        self.app = app
        self._scene = self._active = self._revision = self._last_cut = None
        self._syncing = False
        self.box = ui.VStack(height=0, spacing=4)
        with self.box:
            with ui.HStack(height=26, spacing=4):
                self.outside = ui.Button("Outside", width=82, clicked_fn=app.show_outside)
                self.picker = ui.HStack(spacing=4)
            with ui.HStack(height=24, spacing=4):
                ui.Label("Cut Z (m)", width=64)
                # Normalised slider avoids rounding away small height changes
                # in plants surveyed far from the origin. Text accepts metres.
                self.slider = guarded_field(app, ui.FloatSlider(min=.01, max=100., format="%.2f%%"))
                self.slider.tooltip = "Adjust height between plant bottom and top. Press Apply to update the view."
                self.field = guarded_field(app, ui.StringField(width=95))
                self.apply = ui.Button("Apply", width=65, clicked_fn=self._apply)
                self.slider.model.add_value_changed_fn(self._slide)
            self.note = ui.Label("", height=0, word_wrap=True, style={"font_size": 13})

    @property
    def label(self):
        cut = self.app.view.cut_height
        if cut is None:
            return "All heights"
        name = self._active.name if self.source_index is not None else "Custom"
        return f"{name} / base Z < {cut:.12g} m"

    @property
    def source_index(self):
        if self._active is not None and self._named_cut == self.app.view.cut_height:
            return self._active.index
        return None

    def reset(self):
        self._scene = self._active = None
        self.refresh()

    def restore(self, cut, source_index=None):
        """Sync UI after the caller restored the view. Never move the camera."""
        self.refresh()
        if self.box.visible:
            self._select(source_index if cut is not None else None, cut)
            self._sync_height(cut)

    def _select(self, index, cut=None):
        for pos, floor in enumerate(self._floors.levels, 1):
            if floor.index == index:
                self.combo.model.get_item_value_model().set_value(pos)
                self._active = floor
                self._named_cut = floor.cut if cut is None else cut
                return True
        if index is None or cut is not None:
            self._active = None
            if self._floors.levels:
                self.combo.model.get_item_value_model().set_value(0)
        return False

    def refresh(self):
        """Update once per revision. Do not discard pending manual text on redraw."""
        app = self.app
        sc = app.demo.scenario
        self.box.visible = sc is not None and not app._column
        if not self.box.visible:
            return
        cut = app.view.cut_height
        if self._scene is not sc or self._revision != sc.editor.revision:
            previous = self.source_index if self._scene is sc else None
            self._scene, self._revision = sc, sc.editor.revision
            self._floors = catalogue(sc.model, app.view._box_lo, app.view._box_hi)
            self.picker.clear()
            levels = self._floors.levels
            self.picker.visible = bool(levels)
            with self.picker:
                if levels:
                    self.combo = ui.ComboBox(0, "Choose floor", *(f.name for f in levels))
                    self.go = ui.Button("Show", width=65, clicked_fn=lambda: self._chosen(levels))
            self._select(previous, cut)
            self.outside.enabled = bool(len(sc.model.floor))
            self.slider.enabled = self.field.enabled = self.apply.enabled = self._floors.top > self._floors.bottom
            hint = "Estimated cut heights." if levels else "No floor labels. Use Cut Z."
            if self._floors.shared_height:
                hint = "Labels share a height. Adjust Cut Z if needed."
            self.note.text = (hint + " Objects crossing the cut stay visible."
                              if self.outside.enabled else "No objects to display.")
        elif self._last_cut == cut:
            return
        # A temporary locator can restore a different cut during show_floor.
        # Keep the intended selection. source_index only advertises it while
        # its cut is actually in effect.
        self._sync_height(cut)

    def _sync_height(self, cut):
        self._last_cut = cut
        f = self._floors
        value = f.top if cut is None else cut
        self._syncing = True
        try:
            self.field.model.set_value(str(value))
            if f.top > f.bottom:
                percent = 100. * (value - f.bottom) / (f.top - f.bottom)
                self.slider.model.set_value(max(.01, min(100., percent)))
        finally:
            self._syncing = False

    def _slide(self, model):
        if self._syncing or self._scene is None:
            return
        self.field.model.set_value(str(slider_height(model.as_float, self._floors)))

    def _chosen(self, levels):
        if levels is not self._floors.levels or self._scene is not self.app.demo.scenario:
            return
        idx = self.combo.model.get_item_value_model().as_int
        if 0 < idx <= len(levels):
            self.show(levels[idx - 1].index)
        else:
            self.app.alert.text = "Choose a floor first."

    def show(self, index):
        """Apply an existing source floor tag, never a dense menu position."""
        self.refresh()
        if not self.box.visible or not self._select(index):
            return False
        floor = self._active
        self.app.show_floor(floor.ids, floor.cut, floor.name)
        return True

    def _apply(self):
        self.refresh()
        if not self.box.visible:
            return
        f = self._floors
        cut = manual_height(self.field.model.as_string, f)
        if cut is None:
            self.app.alert.text = f"Use a cut above {f.bottom} m and at most {f.top} m."
            return
        self._select(None)
        self.app.show_floor(None, cut, "Custom")
