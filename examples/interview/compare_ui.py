"""Edit proposal controls. Only App owns the viewport and transaction buttons."""
import omni.ui as ui

from batch_measure import Page, label, row
from layout_compare import SCOPES, compare_preview
import presentation as p


_NAMES = ("Whole plant", "Equipment x building")
_CHANGES = ("added", "resolved", "persisting", "pending")


class Comparison:
    def __init__(self, app):
        self.app = app
        self.result = self.side = None
        self._rows = {}
        self.box = ui.VStack(height=0, spacing=4, visible=False)
        with self.box:
            with row():
                self.scope_menu = ui.ComboBox(0, *_NAMES)
                self.scope = self.scope_menu.model.get_item_value_model()
                self.run = ui.Button("Compare layouts", clicked_fn=self.compare)
                self.run.tooltip = "Compare the committed design and this endpoint across all floors"
            self.info = label(color=p.CYAN)
            self.controls = ui.VStack(height=0, spacing=4, visible=False)
            with self.controls:
                with row():
                    self.original = ui.Button("Original", clicked_fn=lambda: self.show("before"))
                    self.proposal = ui.Button("Proposal", clicked_fn=lambda: self.show("after"))
                    self.resume = ui.Button("Resume edit", clicked_fn=self.reset)
                with row():
                    ui.Label("Open a pair", width=95)
                    self.filter = ui.ComboBox(0, "Added", "Resolved", "Persisting", "Review")
                    self.category = self.filter.model.get_item_value_model()
                self.page = Page(40, self._page)
        self.scope.add_value_changed_fn(lambda _: self.reset())
        self.category.add_value_changed_fn(lambda _: self._page(0))

    def _current(self):
        a = self.app
        return (a.placing and a.frame is not None and not a.inputs.dirty and not a.inputs.busy
                and a.motion.layout == (a.mode == "Layout")
                and a.motion.settled and a.motion.target_id == a.frame["target_id"]
                and a.frame["xyz_mm"] == a.inputs.coords.mm)

    def sync(self):
        a = self.app
        valid = self._current()
        if self.result is not None and (not valid or self.result["target_id"] != a.frame["target_id"]):
            self.reset()
        self.box.visible = bool(a.placing and not a._detail and a.frame and not a.inputs.dirty)
        self.run.enabled = valid and self.side is None

    def reset(self):
        restore = self.side is not None
        self.result = self.side = None
        self._rows.clear()
        self.page.hide()
        self.controls.visible = False
        self.info.text = ""
        if restore:
            self.app.show_comparison_pose(None)
            self.run.enabled = self._current()

    def compare(self):
        self.sync()
        if not self.run.enabled or self.app._detail:
            return
        self.reset()
        a = self.app
        scope = SCOPES[self.scope.as_int]
        try:
            r = compare_preview(a.motion, a.frame["target_id"], scope)
        except (RuntimeError, ValueError, ImportError, OverflowError) as exc:
            self.info.text = f"REVIEW   /   {exc}"
            return
        self.result = r
        self._rows = {side: {(x["a"], x["b"]): x for x in r[side]["rows"]}
                      for side in ("before", "after")}
        self.controls.visible = True
        self.category.set_value(next((i for i, key in enumerate(_CHANGES) if r[key]), 0))
        self._render()

    def show(self, side):
        if side not in ("before", "after", None):
            raise ValueError("unknown comparison view")
        self.sync()
        if self.result is None or self.app._detail or self.side == side:
            return
        self.side = side
        self.run.enabled = side is None
        self.app.show_comparison_pose(side)
        if self.result is not None:
            self._render()

    def _render(self):
        r = self.result
        before, after = r["before"], r["after"]
        view = {None: "Editing", "before": "Original", "after": "Proposal"}[self.side]
        note = "Path not checked" if self.app.motion.layout else "Endpoint comparison only"
        if not before["complete"] or not after["complete"]:
            note += "   /   REVIEW"
        self.info.text = (
            f"{view}   /   {_NAMES[self.scope.as_int]}   /   {note}\n"
            f"REV {before['revision']}  ->  {r['target_id']}   /   "
            f"{before['reported_count']:,} -> {after['reported_count']:,} reported pairs\n"
            f"{len(r['added']):,} added   /   {len(r['resolved']):,} resolved   /   "
            f"{len(r['persisting']):,} persisting   /   {len(r['pending']):,} for review"
        )
        self.original.enabled = self.side != "before"
        self.proposal.enabled = self.side != "after"
        self._page(0)

    def _evidence(self, pair):
        # A resolved violation is usually present only in the original list.
        # For persistent findings let the user inspect either measured version.
        order = ("before", "after") if self.side == "before" else ("after", "before")
        for side in order:
            if pair in self._rows[side]:
                return side, self._rows[side][pair]
        return None, None

    def _page(self, number):
        r = self.result
        if r is None:
            return
        key = _CHANGES[self.category.as_int]
        pairs = r[key]
        target_id, scope = r["target_id"], r["scope"]

        def describe(pair):
            side, evidence = self._evidence(pair)
            if evidence is None:
                text = f"#{pair[0]} / #{pair[1]}   /   REVIEW\nNo measured row"
                return text, text
            name = "Original" if side == "before" else "Proposal"
            tags = self.app.demo.scenario.model.tag
            title = " / ".join(f"#{i} {tags[i][:14]}" for i in pair)
            metric = p.metric(evidence)
            return f"{title}\n{name}   /   {metric}", f"{name}   /   {p.identity(evidence)}\n{metric}"

        def select(pair):
            self.sync()
            result = self.result
            if (result is None or self.app._detail or _CHANGES[self.category.as_int] != key
                    or result["target_id"] != target_id or result["scope"] != scope):
                return
            side, evidence = self._evidence(pair)
            if evidence is not None:
                self.show(None)
                if self.result is result:
                    self.app._inspect(result["base" if side == "before" else "snapshot"], evidence)

        self.page.show(pairs, number, describe, select, "No pairs in this category.")
        for button, pair in zip(self.page.buttons, pairs[5*number:5*number+5]):
            button.enabled = self._evidence(pair)[0] is not None
