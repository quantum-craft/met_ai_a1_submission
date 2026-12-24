"""Small paged scene browser. Input text is never a placement or a permission."""
from pathlib import Path
import omni.ui as ui

import catalog
import floors
import presentation as p
import repairs
from fabclash.fab import CLASS_NAMES


def guarded_field(app, widget):
    widget.model.add_begin_edit_fn(app.inputs.begin_field)
    widget.model.add_end_edit_fn(app.inputs.end_field)
    return widget


class PlantTools:
    def __init__(self, app):
        self.app = app
        self.file = ui.CollapsableFrame("Plant file", collapsed=True, height=0)
        with self.file:
            with ui.VStack(height=0, spacing=3):
                ui.Label("JSON path    /    Open replaces the current plant", height=0, word_wrap=True)
                with ui.HStack(height=26, spacing=4):
                    self.path = guarded_field(app, ui.StringField())
                    self.paste_button = ui.Button("Paste path", width=92, clicked_fn=self.paste_path)
                self.path.tooltip = "Paste the path to a scene file. Save copy requires an unused path."
                with ui.HStack(height=26, spacing=4):
                    self.load = ui.Button("Open plant", clicked_fn=self.open)
                    self.save = ui.Button("Save copy", clicked_fn=self.save_copy)
                self.message = ui.Label("", height=0, word_wrap=True)
        self.finder = ui.CollapsableFrame("Find object", collapsed=True, height=0)
        with self.finder:
            with ui.VStack(height=0, spacing=4):
                self.hint = ui.Label("", height=0, word_wrap=True, style={"font_size": 13})
                with ui.HStack(height=24, spacing=4):
                    self.role_slot = ui.HStack(width=108)
                    self.search = guarded_field(app, ui.StringField())
                    self.search.tooltip = "Search by name or role within the selected category. #42 matches local ID 42."
                    self.find = ui.Button("Find", width=60, clicked_fn=lambda: self.refresh())
                    ui.Button("Reset", width=55, clicked_fn=self.reset_search)
                self.matched = ui.Label("", height=18)
                self.cards = ui.VStack(height=0, spacing=3)
                self.pager = ui.HStack(height=24, spacing=4)
                with self.pager:
                    self.prev = ui.Button("Prev", clicked_fn=lambda: self.refresh(self.number - 1))
                    self.jump = guarded_field(app, ui.IntField())
                    ui.Button("Go", clicked_fn=lambda: self.refresh(self.jump.model.as_int))
                    self.next = ui.Button("Next", clicked_fn=lambda: self.refresh(self.number + 1))
        self.pending = None
        self.number = 1
        self.buttons = {}
        self.labels = {}

    def reset(self):
        sc = self.app.demo.scenario
        self.path.model.set_value(str(sc.source or ""))
        self.pending = None
        self.save.enabled = sc.external
        self.message.text = "Save copy writes committed poses only." if sc.external else "Open an external JSON plant."
        self.finder.collapsed = self.file.collapsed = True
        self.search.model.set_value("")
        self.roles = sorted(set(sc.model.cls), key=CLASS_NAMES.__getitem__)
        self.role_slot.clear()
        with self.role_slot:
            self.role = ui.ComboBox(0, "All roles", *(CLASS_NAMES[r] for r in self.roles))
            self.role.tooltip = "Filter by the object roles in this plant."
        self.role_index = self.role.model.get_item_value_model()
        self.role_index.add_value_changed_fn(lambda _: self.refresh())
        self.refresh()

    def paste_path(self):
        """Replace rather than append, even on a second click."""
        import omni.kit.clipboard
        path = omni.kit.clipboard.paste().strip().strip('"')
        if not path or '\n' in path or '\r' in path:
            self.message.text = "Copy a single file path first."
            return
        self.path.focus_keyboard(False)
        self.path.model.set_value(path)
        self.pending = None
        self.message.text = "Path replaced. Open plant loads the file."

    def open(self):
        a = self.app
        path = self.path.model.as_string.strip().strip('"')
        if not path:
            self.message.text = "Enter the path of a plant JSON file."
            return
        request = (a.demo.epoch, a.demo.revision, path)
        if a.demo.revision and request != self.pending:
            self.pending = request
            self.message.text = "Unsaved edits. Press Open plant again to replace this revision."
            return
        self.pending = None
        try:
            a.demo.open_plant(path)
        except (OSError, RuntimeError, ValueError, TypeError, OverflowError) as exc:
            self.message.text = f"Could not open. Current plant retained. {exc}"
            return
        a._mount(False, "Inspect")

    def save_copy(self):
        sc = self.app.demo.scenario
        if not sc.external:
            return
        self.pending = None
        path = Path(self.path.model.as_string.strip().strip('"'))
        if path.suffix.lower() != ".json":
            self.message.text = "Give the copy a new .json filename."
            return
        try:
            sc.plant.save_copy(path)
        except FileExistsError:
            self.message.text = "File exists. Choose a new .json filename."
        except (OSError, RuntimeError, ValueError) as exc:
            self.message.text = f"Save failed. {exc}"
        else:
            self.message.text = f"Saved REV {self.app.demo.revision} to {path}"

    def reset_search(self):
        self.search.model.set_value("")
        if self.role_index.as_int:
            self.role_index.set_value(0)  # Triggers refresh.
        else:
            self.refresh()

    def refresh(self, number=1):
        a = self.app
        sc = a.demo.scenario
        model = sc.model
        ids = catalog.matching(model, self.search.model.as_string)
        if self.role_index.as_int:
            role = self.roles[self.role_index.as_int - 1]
            ids = [i for i in ids if model.cls[i] == role]
        self.matches = tuple(ids)
        result = catalog.page(ids, number, catalog.OBJECTS_PER_PAGE)
        self.number = result.number
        self.jump.model.set_value(result.number)
        self.matched.text = (f"{result.count:,} objects   /   Page {result.number} of {result.pages}"
                             if result.count else "No matches. Reset clears the role and search.")
        self.pager.visible = result.pages > 1
        self.prev.enabled = result.number > 1
        self.next.enabled = result.number < result.pages
        self.cards.clear()
        self.buttons = {}
        self.labels = {}
        self.token = object()
        token = self.token
        def action(body, op):
            def select():
                if a.demo.scenario is sc and self.token is token:
                    self.select(body, op)
            return select

        with self.cards:
            for i in result.items:
                pick = repairs.choice(a.demo, i)
                level = floors.floor_label(model, model.floor[i])
                name = f"{model.tag[i]}  /  {CLASS_NAMES[model.cls[i]]}  /  {level}  /  #{i}"
                self.labels[i] = ui.Label("", height=0, word_wrap=True), name
                with ui.HStack(height=23, spacing=3):
                    title = {"move": "Edit", "restore": "Use Inspect", "fixed": "Fixed"}[pick.kind]
                    edit = ui.Button(title,
                                     enabled=pick.kind == "move", clicked_fn=action(i, "edit"))
                    edit.tooltip = pick.note or "Translate this object"
                    self.buttons[i] = (edit, ui.Button("Use as A", clicked_fn=action(i, "a")),
                                       ui.Button("Use as B", clicked_fn=action(i, "b")),
                                       ui.Button("Locate", clicked_fn=action(i, "locate")))
        self.update_selection()

    def update_selection(self):
        """Repaint the existing page without changing its query, row callbacks or scroll."""
        a = self.app
        measuring = a.mode == "Measure"
        inspecting = a.mode == "Inspect"
        side = a.measure_side
        if measuring:
            self.hint.text = f"Find object {side.upper()} by role or name. Locate only changes the view."
        elif inspecting:
            self.hint.text = "Browse by role or name. Use as A or B opens Measure."
        else:
            self.hint.text = "Locate changes the view. Edit selects a movable object or its linked group."
        for i, (edit, first, second, locate) in self.buttons.items():
            edit.visible = not measuring
            markers = []
            colour = p.WHITE
            for key, button, tint, order in (("a", first, p.CYAN, "first"), ("b", second, p.GOLD, "second")):
                button.visible = inspecting or (measuring and side == key)
                button.text = f"Choose {order} ({key.upper()})" if measuring else f"Use as {key.upper()}"
                button.tooltip = f"Use this object as {key.upper()} in Measure."
                if (measuring or inspecting) and a.measure_picks[key] == i:
                    markers.append(f"[{key.upper()}]")
                    colour = tint
            if a.mode in ("Move", "Layout") and a.demo.scenario.anchor == i:
                markers.append("[Editing]")
                colour = p.CYAN
            if a.located_id == i:
                markers.append("[Viewing]")
                if colour == p.WHITE:
                    colour = p.CYAN
            locate.tooltip = "Show this object in the viewport. Measurement selections stay unchanged."
            label, name = self.labels[i]
            label.text = " ".join([*markers, name])
            label.tooltip = label.text
            label.style = {"color": colour, "font_size": 13}

    def select(self, i, operation):
        a = self.app
        if a.inputs.busy or a.inputs.dirty:
            a.alert.text = "Finish or cancel the current draft first."
            return
        if operation == "edit" and a.mode != "Measure":
            a.edit_body(i)
        elif operation == "locate":
            a.locate_object(i)
        elif operation in ("a", "b"):
            if a.mode == "Inspect" or (a.mode == "Measure" and operation == a.measure_side):
                a.set_measure_body(i, operation)
