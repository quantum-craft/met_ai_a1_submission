"""Measure actual object sets, independent of viewport filters or demonstration data."""
from collections import defaultdict
import math
import time

import omni.ui as ui
from fabclash.fab import CLASS_NAMES

import catalog
from floors import floor_label
from nearest import Nearest
from plant_tools import guarded_field
import presentation as p


UNRANKED = {
    "outside_radius": "No candidate within radius",
    "self_only": "Only itself in B",
    "no_rule": "No applicable margin rule",
    "review": "REVIEW / Uncertain measurement or radius",
}


def label(text="", color=p.WHITE):
    return ui.Label(text, height=0, word_wrap=True, style={"font_size": 13, "color": color})


def row():
    return ui.HStack(height=25, spacing=4)


class Page:
    """Keep the active Kit controls alive while a click changes the page."""
    def __init__(self, height, navigate, *, app=None):
        self.number = 0
        self.box = ui.VStack(height=0, spacing=3, visible=False)
        with self.box:
            self.empty = label(color=p.GOLD)
            self.buttons = [ui.Button("", height=height) for _ in range(5)]
            self.pager = row()
            with self.pager:
                self.prev = ui.Button("Prev", clicked_fn=lambda: navigate(self.number-1))
                self.count = label()
                self.jump = None
                if app is not None:
                    self.jump = guarded_field(app, ui.IntField(width=54))
                    self.jump.tooltip = "Enter a page number."
                    self.go = ui.Button("Go", width=40, clicked_fn=lambda: navigate(self.jump.model.as_int - 1))
                self.next = ui.Button("Next", clicked_fn=lambda: navigate(self.number+1))

    def hide(self):
        self.box.visible = False

    def show(self, items, number, describe, select, empty=""):
        n = len(items)
        pages = max(1, (n + len(self.buttons) - 1) // len(self.buttons))
        self.number = number = min(max(0, number), pages - 1)
        if self.jump is not None:
            self.jump.model.set_value(number + 1)
        self.empty.visible = not n
        self.empty.text = empty
        for k, btn in enumerate(self.buttons, len(self.buttons)*number):
            btn.visible = k < n
            if k < n:
                item = items[k]
                btn.text, btn.tooltip = describe(item)
                btn.set_clicked_fn(lambda i=item: select(i))
        self.pager.visible = pages > 1
        self.prev.enabled = number > 0
        self.next.enabled = number + 1 < pages
        self.count.text = f"{number+1} / {pages}"
        self.box.visible = bool(n or empty)


class Group:
    """A single selection, a role, an asset or a user-built set of local IDs."""
    def __init__(self, batch, side):
        self.batch, self.side = batch, side
        self.members = set()
        self.groups = {}
        self.ids = ()
        self.asset = None
        with row():
            ui.Label(side.upper(), width=16)
            self.source = ui.ComboBox(0 if side == "a" else 2, "Selected", "Role", "Asset", "My set", width=106)
            self.index = self.source.model.get_item_value_model()
            self.role_slot = ui.HStack()
            self.single = label()
            self.custom = ui.HStack(spacing=3)
            with self.custom:
                ui.Button("+ Picked", clicked_fn=self.add).tooltip = "Add the chosen " + side.upper()
                ui.Button("+ Found", clicked_fn=self.add_matches).tooltip = "Add all matching objects from Find object"
                ui.Button("Clear", clicked_fn=lambda: self.change_members(()))
            self.filter = ui.HStack(spacing=3)
            with self.filter:
                self.query = guarded_field(batch.app, ui.StringField())
                self.query.tooltip = "Filter by mesh asset name. Leave blank to browse all."
                ui.Button("Browse", width=63, clicked_fn=self.browse)
        self.options = Page(22, self.browse)
        self.summary = label(color=p.CYAN)
        self.index.add_value_changed_fn(lambda _: self.changed())
        self.query.model.add_value_changed_fn(lambda _: self.typing())

    def reset(self, groups):
        self.groups = groups
        self.asset = None
        self.members.clear()
        self.options.hide()
        self.index.set_value(0 if self.side == "a" else 2)
        self.query.model.set_value("")
        self.role_slot.clear()
        with self.role_slot:
            self.roles = sorted(groups["role"])
            self.combo = ui.ComboBox(0, "Choose role", *self.roles)
            self.role = self.combo.model.get_item_value_model()
            self.role.add_value_changed_fn(lambda _: self.changed())
        self.changed()

    def typing(self):
        if self.index.as_int == 2 and not self.batch.syncing:
            self.asset = None
            self.changed()
            self.browse()

    def browse(self, page=0):
        query = self.query.model.as_string.casefold().strip()
        names = [name for name in self.batch.assets if query in name.casefold()]

        def describe(name):
            count = len(self.groups["asset"][name])
            return f"{count:,}   /   {name}", name

        self.options.show(names, page, describe, self.choose_asset, "No matching assets.")

    def choose_asset(self, name):
        self.asset = name
        self.changed()

    def add(self):
        i = self.batch.app.measure_picks[self.side]
        if i is not None and 0 <= i < len(self.batch.app.demo.scenario.model):
            self.change_members(self.members | {i})
        else:
            self.batch.info.text = "Choose " + self.side.upper() + " above before adding it."

    def add_matches(self):
        tools = self.batch.app.tools
        # Read pending text as well as the last page explicitly opened with Find.
        tools.refresh(tools.number)
        self.change_members(self.members.union(tools.matches))

    def change_members(self, items):
        self.members = set(items)
        self.changed()

    def changed(self):
        if self.batch.syncing:
            return
        self.options.hide()
        self.batch.invalidate()
        self.refresh()

    def refresh(self):
        app = self.batch.app
        mode = self.index.as_int
        self.single.visible, self.role_slot.visible = mode == 0, mode == 1
        self.filter.visible, self.custom.visible = mode == 2, mode == 3
        self.summary.visible = mode != 0
        if mode == 0:
            i = app.measure_picks[self.side]
            self.ids = (i,) if i is not None and 0 <= i < len(app.demo.scenario.model) else ()
            self.single.text = f"#{i}  {app.demo.scenario.model.tag[i]}" if self.ids else "Choose " + self.side.upper() + " above"
            self.title = f"#{i}" if self.ids else "empty"
            return
        if mode == 1:
            k = self.role.as_int
            self.title = self.roles[k-1] if k else "No role selected"
            self.ids = self.groups["role"].get(self.title, ()) if k else ()
        elif mode == 2:
            self.title = self.asset or "Browse and choose an asset"
            self.ids = self.groups["asset"].get(self.asset, ())
        else:
            self.title = "My set"
            self.ids = tuple(sorted(self.members))
        model = app.demo.scenario.model
        sample = ", ".join(f"#{i} {model.tag[i][:20]}" for i in self.ids[:2])
        self.summary.text = f"{self.title}   /   {len(self.ids):,} objects" + (f"   /   {sample}" if sample else "")


class Batch:
    """A time-sliced job bound to one committed snapshot."""
    def __init__(self, app):
        self.app = app
        self.syncing = True
        self.job = self.iterator = None
        self._generation = 0
        self._picks = None
        self.opening = False
        self.box = ui.CollapsableFrame("Find nearest   /   Batch clearance", collapsed=True, height=0)
        with self.box, ui.VStack(height=0, spacing=4):
            label("All floors, including hidden objects. Pick a role or a mesh asset, or add objects to My set.", p.MUTED)
            self.a, self.b = Group(self, "a"), Group(self, "b")
            with row():
                self.kind = ui.ComboBox(0, "Nearest K", "Within radius")
                self.value = guarded_field(app, ui.StringField(width=66))
                self.unit = ui.Label("K", width=24)
                self.sort = ui.ComboBox(0, "Distance", "Least margin")
            self.value.model.set_value("1")
            self.query_mode = self.kind.model.get_item_value_model()
            self.order = self.sort.model.get_item_value_model()
            self.query_mode.add_value_changed_fn(self._change_mode)
            self.value.model.add_value_changed_fn(lambda _: self.invalidate())
            self.order.add_value_changed_fn(lambda _: self.invalidate())
            self.run = ui.Button("Find nearest", height=26, clicked_fn=self.start)
            self.info = label(color=p.CYAN)
            self.switch_list = ui.Button("", height=26, visible=False, clicked_fn=self.toggle_list)
            self.results = Page(40, self.page, app=app)
            self.sources = ui.VStack(height=0, spacing=3, visible=False)
            self.source_ids = ()
            with self.sources:
                self.source_summary = label(color=p.GOLD)
                with row():
                    ui.Label("Filter A", width=56)
                    self.source_filter = guarded_field(app, ui.StringField())
                    self.source_filter.tooltip = "Filter unranked sources by name, role or #local ID."
                    ui.Button("Reset", width=58, clicked_fn=lambda: self.source_filter.model.set_value(""))
                self.source_page = Page(40, self.show_sources, app=app)
                self.source_filter.model.add_value_changed_fn(lambda _: self.filter_sources())
        self.syncing = False

    def _change_mode(self, model):
        radius = bool(model.as_int)
        self.unit.text = "m" if radius else "K"
        self.value.model.set_value("3" if radius else "1")
        self.invalidate()

    def reset(self):
        self.syncing = True
        model = self.app.demo.scenario.model
        groups = {"asset": defaultdict(list), "role": defaultdict(list)}
        for i, (mesh, role) in enumerate(zip(model.mesh, model.cls)):
            groups["asset"][model.mesh_names[mesh]].append(i)
            groups["role"][CLASS_NAMES[role]].append(i)
        self.assets = sorted(groups["asset"], key=lambda x: (-len(groups["asset"][x]), x))
        self.a.reset(groups)
        self.b.reset(groups)
        self.box.collapsed = True
        self._picks = None
        self.syncing = False
        self.invalidate()

    def invalidate(self, message=""):
        if self.syncing:
            return
        self.job = self.iterator = None
        self._generation += 1
        self.results.hide()
        self.switch_list.visible = self.sources.visible = False
        self.source_ids = ()
        self.source_filter.model.set_value("")
        self.info.text = message
        self.run.text = "Search radius" if self.query_mode.as_int else "Find nearest"

    def refresh(self):
        a = self.app
        self.box.visible = a.mode == "Measure" and not a._detail and not a._column
        picks = tuple(a.measure_picks.values())
        if self._picks != picks:
            if not self.opening and self._picks is not None and self.job is not None:
                self.invalidate()
            self._picks = picks
            self.a.refresh()
            self.b.refresh()
        if self.iterator is not None and not self.box.visible:
            self.invalidate("Search cancelled.")

    def start(self):
        if self.iterator is not None:
            self.invalidate("Search cancelled.")
            return
        self.invalidate()
        a = self.app
        a.measure_ui.stop_pick()
        self.a.refresh()
        self.b.refresh()
        if not self.a.ids or not self.b.ids:
            self.info.text = "Empty selection. Choose a source A and candidates B."
            return
        value = self.value.model.as_string
        radius = bool(self.query_mode.as_int)
        try:
            k = None if radius else int(value)
            r = float(value) if radius else None
            if (radius and (not math.isfinite(r) or r < 0)) or (not radius and k < 1):
                raise ValueError
        except (ValueError, OverflowError):
            self.info.text = "Enter a nonnegative radius in metres." if radius else "Enter a positive integer for K."
            return
        order = "margin" if self.order.as_int else "distance"
        self.scope = (f"REV {a.demo.revision}   /   {self.a.title} ({len(self.a.ids):,}) x "
                      f"{self.b.title} ({len(self.b.ids):,})   /   "
                      + (f"within {r:g} m" if radius else f"top {k} per A") + " by " + order)
        self.job = Nearest(a.inspector.snapshot, self.a.ids, self.b.ids, k=k, radius_m=r, order=order,
                           max_rows=50_000)
        self.iterator = iter(self.job)
        self.info.text = self.scope + "\nSearching..."
        self.run.text = "Cancel search"
        a.tools.finder.collapsed = True

    def current(self):
        a = self.app
        return (self.job is not None and a.mode == "Measure" and not a._column
                and self.job.snapshot.is_current(a.demo.scenario.editor)
                and a.inspector.snapshot is self.job.snapshot)

    def step(self):
        if self.iterator is None:
            return
        try:
            if not self.current():
                self.invalidate("Changed revision. Search again.")
                return
            end = time.perf_counter() + .009
            while time.perf_counter() < end:
                next(self.iterator)
        except StopIteration:
            self.iterator = None
            self.run.text = "Search again"
            self.page(0)
            if self.job and self.job.missing:
                self.switch_list.visible = bool(self.job.rows)
                self.switch_list.text = f"View unranked sources   ({self.job.missing:,})"
                if not self.job.rows:
                    self.toggle_list()
        except (ValueError, IndexError, RuntimeError, ImportError, OverflowError) as exc:
            self.invalidate(f"REVIEW   /   {exc}")
        else:
            j = self.job
            self.info.text = f"{self.scope}\nSearching   {j.done:,} / {j.total:,} sources   /   {j.queries:,} exact queries"

    def page(self, number):
        if self.iterator is not None or self.sources.visible:
            return
        if not self.current():
            self.invalidate("Changed revision. Search again.")
            return
        job = self.job
        n = len(job.rows)
        note = f"{n:,} pairs   /   {job.queries:,} exact queries"
        if job.missing:
            noun = "source" if job.missing == 1 else "sources"
            note += f"   /   {job.missing:,} {noun} without a ranked result"
        if not n:
            note = ("No candidates within this radius. Try a larger radius or Nearest K."
                    if "outside_radius" in job.unranked.values() else "No distinct candidates. Check A and B.")
            noun = "source" if job.total == 1 else "sources"
            note += f"   /   {job.total:,} {noun} without a match"
        if job.status == "REVIEW":
            note = "REVIEW   /   Uncertain ranking. " + note
        elif n and job.status == "NO_CANDIDATES":
            note = "No applicable clearance rule. " + note
        self.info.text = self.scope + "\n" + note
        token = self._generation

        def describe(entry):
            text = self.format_row(entry)
            return text, text

        self.results.show(job.rows, number, describe, lambda entry: self.open(entry, token))

    def toggle_list(self):
        if not self.current() or self.iterator is not None or not self.job.missing:
            return
        if self.sources.visible:
            if self.job.rows:
                self.sources.visible = False
                self.switch_list.text = f"View unranked sources   ({self.job.missing:,})"
                self.page(self.results.number)
            return
        self.switch_list.text = f"Back to pairs   ({len(self.job.rows):,})"
        self.results.hide()
        self.sources.visible = True
        self.filter_sources()

    def filter_sources(self):
        if not self.sources.visible or not self.current():
            return
        model = self.app.demo.scenario.model
        query = self.source_filter.model.as_string.strip()
        ids = self.job.unranked
        if query:
            ids = (i for i in catalog.matching(model, query) if i in self.job.unranked)
        self.source_ids = tuple(ids)
        self.source_summary.text = (f"Unranked A   /   {len(self.source_ids):,} of {self.job.missing:,}"
                                    "   /   Select to locate")
        self.show_sources(0)

    def show_sources(self, number):
        if not self.sources.visible or not self.current():
            return
        model = self.app.demo.scenario.model
        token = self._generation

        def describe(i):
            name = model.tag[i]
            short = name if len(name) <= 22 else name[:19] + "..."
            floor = floor_label(model, model.floor[i])
            reason = UNRANKED[self.job.unranked[i]]
            title = f"#{i} {short}   /   {floor}"
            tip = f"#{i} {name}   /   {CLASS_NAMES[model.cls[i]]}   /   {floor}"
            return f"{title}\n{reason}", f"{tip}\n{reason}\nLocate without changing A or B."

        self.source_page.show(self.source_ids, number, describe,
                              lambda i: self.locate_source(i, token), "No matching sources. Reset the filter.")

    def locate_source(self, i, token):
        if (token == self._generation and self.sources.visible and not self.app._detail
                and self.current() and i in self.job.unranked):
            self.app.locate_object(i)

    def format_row(self, entry):
        tags = self.app.demo.scenario.model.tag
        ids = " / ".join(f"#{i} {tags[i][:12]}" for i in (entry["a"], entry["b"]))
        state = entry["verdict"].replace("NOT_APPLICABLE", "Measure only")
        if entry["candidate"] == "review":
            state = "REVIEW"
        elif entry["candidate"] == "no_rule":
            state = "No rule / unranked"
        rank = f"{entry['rank']}. " if entry["rank"] else ""
        gap, margin = entry.get("distance_m"), entry.get("margin_m")
        measure = "Unresolved" if gap is None else p.display_gap(gap)
        if entry.get("overlap_m3"):
            measure = "Overlap " + p.volume(entry["overlap_m3"])
        if margin is not None:
            measure += "   /   " + p.display_gap(margin, signed=True) + " margin"
        return f"{rank}{ids}\n{state}   /   {measure}"

    def open(self, entry, token):
        if token != self._generation or not self.current() or self.app._detail or self.sources.visible:
            return
        self.opening = True
        a = self.app
        try:
            a.measure_ui.stop_pick()
            a._restore_plant()
            a._set_pair(entry["a"], entry["b"])
            a._inspect(self.job.snapshot, entry)
            if entry["radius_boundary"] and a._detail:
                a.alert.text = "REVIEW   /   The distance interval straddles the search radius."
        finally:
            self.opening = False
