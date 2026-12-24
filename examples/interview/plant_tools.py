"""Small paged scene browser. Input text is never a placement or a permission."""
from pathlib import Path
import omni.ui as ui

import catalog
import repairs
from fabclash.fab import ACCESS, CLASS_NAMES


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
                ui.Label("JSON path    /    Open replaces the current plant", height=18)
                self.path = guarded_field(app, ui.StringField(height=24))
                self.path.tooltip = "Paste the path to a scene file. Save copy requires an unused path."
                with ui.HStack(height=26, spacing=4):
                    self.load = ui.Button("Open plant", clicked_fn=self.open)
                    self.save = ui.Button("Save copy", clicked_fn=self.save_copy)
                self.message = ui.Label("", height=0, word_wrap=True)
        self.finder = ui.CollapsableFrame("Find object   /   Edit or set A and B", collapsed=True, height=0)
        with self.finder:
            with ui.VStack(height=0, spacing=4):
                with ui.HStack(height=24, spacing=4):
                    self.search = guarded_field(app, ui.StringField())
                    self.search.tooltip = "Source ID or role, e.g. precision. #42 uses local ID 42."
                    self.find = ui.Button("Find", width=60, clicked_fn=lambda: self.refresh())
                    ui.Button("All", width=49, clicked_fn=self.reset_search)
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

    def reset(self):
        sc = self.app.demo.scenario
        self.path.model.set_value(str(sc.source or ""))
        self.pending = None
        self.save.enabled = sc.external
        self.message.text = "Save copy writes committed poses only." if sc.external else "Open an external JSON plant."
        self.finder.collapsed = self.file.collapsed = True
        self.reset_search()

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
        self.refresh()

    def refresh(self, number=1):
        a = self.app
        sc = a.demo.scenario
        model = sc.model
        ids = catalog.matching(model, self.search.model.as_string)
        result = catalog.page(ids, number, catalog.OBJECTS_PER_PAGE)
        self.number = result.number
        self.jump.model.set_value(result.number)
        self.matched.text = f"{result.count:,} objects   /   Page {result.number} of {result.pages}"
        self.pager.visible = result.pages > 1
        self.prev.enabled = result.number > 1
        self.next.enabled = result.number < result.pages
        self.cards.clear()
        self.buttons = {}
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
                label = f"#{i}  {model.tag[i]}  /  {CLASS_NAMES[model.cls[i]]}"
                if model.floor[i] >= 0:
                    label += f"  /  L{model.floor[i]}"
                ui.Label(label, height=18).tooltip = label
                with ui.HStack(height=23, spacing=3):
                    edit = ui.Button("Edit" if pick.kind == "move" else "Fixed",
                                     enabled=pick.kind == "move", clicked_fn=action(i, "edit"))
                    edit.tooltip = pick.note or "Translate this object"
                    self.buttons[i] = (edit, ui.Button("Set A", clicked_fn=action(i, "a")),
                                       ui.Button("Set B", clicked_fn=action(i, "b")),
                                       ui.Button("Focus", clicked_fn=action(i, "focus")))

    def select(self, i, operation):
        a = self.app
        if a.inputs.busy or a.inputs.dirty:
            a.alert.text = "Finish or cancel the current draft first."
            return
        if operation == "edit":
            a.edit_body(i)
        elif operation == "focus":
            if a._column or a._comparison:
                a.alert.text = "Return to the committed plant first."
                return
            a._leave_detail(restore=True)
            a.view.cut_above(None)
            if a.demo.scenario.model.cls[i] == ACCESS:
                a.volumes.model.set_value(True)
            a._camera(*a.frame_plant(i, avoid_blockers=True))
        else:
            if a.mode != "Measure":
                a.switch_mode("Measure")
            a._restore_plant()
            (a.id_a if operation == "a" else a.id_b).model.set_value(i)
            a.alert.text = f"{operation.upper()} = #{i}   /   Choose the other body, then Measure IDs."
            self.finder.collapsed = False
