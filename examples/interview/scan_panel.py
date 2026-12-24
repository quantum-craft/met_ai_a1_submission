"""Inspect requests, timing and scope indicators, owned by the Kit thread."""
from time import perf_counter

from carb.eventdispatcher import get_eventdispatcher
import omni.kit.app

from inspect_results import NO_CANDIDATES_LABEL, SCOPE_NAMES, confirmed_count, status
from scan_jobs import ScanJobs
import presentation as p

# Kit uses ABGR. The outline means selected scope, independently of the verdict.
COLORS = {"READY": 0xFF493E36, "STALE": 0xFF493E36, "NO_CANDIDATES": 0xFF493E36,
          "CHECKING": 0xFF995919,
          "CLEAR": 0xFF416D20, "BLOCKED": 0xFF4032A2, "REVIEW": 0xFF116E97}
SPINNER = ("|", "/", "-", "\\")


class ScanPanel:
    def __init__(self, app):
        self.app = app
        self.jobs = ScanJobs()
        self.buttons = {"all": app.scan_all, "equipment_structure": app.scan_building}
        self.active = None
        self.records = {}
        self.states = {}
        self._last = {}
        self._display = None
        self._updates = get_eventdispatcher().observe_event(
            0, omni.kit.app.GLOBAL_EVENT_UPDATE, self.tick, observer_name="fabclash inspect results")
        self.invalidate(reload=True)

    def close(self):
        self._updates = None
        self.jobs.close()
        self.records.clear()
        self._display = None

    def invalidate(self, *, reload=False):
        self.jobs.invalidate()
        self.active = self._display = None
        for scope in self.buttons:
            old = self.states.get(scope, "READY")
            self.states[scope] = "READY" if reload or old == "READY" else "STALE"
        self.records.clear()
        self.draw()

    def leave(self):
        """Drop pending results before switching to another workflow or comparison."""
        self.jobs.invalidate()
        self.active = self._display = None
        for scope in self.buttons:
            if self.states[scope] == "CHECKING":
                self.records.pop(scope, None)
                self.states[scope] = "STALE"
        self.draw()

    def draw(self):
        alt = self.app._comparison
        if alt and "pipe" in alt:
            return
        for scope, button in self.buttons.items():
            job = self.records.get(scope)
            state = self.states[scope]
            caption = SCOPE_NAMES[scope]
            selected = self.active == scope
            if alt:
                report = alt["report" if scope == "all" else "structure_report"]
                state = status(report)
                line = "Proposal / " + (NO_CANDIDATES_LABEL if state == "NO_CANDIDATES" else state)
                selected = scope == self.app._scope
            elif state == "READY":
                line = "Check whole plant" if scope == "all" else caption
            elif state == "STALE":
                line = "Recheck"
            elif state == "CHECKING":
                line = "Checking  " + SPINNER[int((perf_counter() - job.started) * 18) % 4]
            elif job is None or job.error:
                line = "REVIEW   /   Retry"
            elif state == "NO_CANDIDATES":
                line = NO_CANDIDATES_LABEL
            elif state == "REVIEW":
                report = job.report
                n = report["pending_count"] or len(report["asset_issues"])
                line = f"REVIEW   /   {n:,} pending"
            else:
                line = f"{state}   /   {confirmed_count(job.report):,}"
            text = line if state == "READY" else caption + "\n" + line
            style = (state, selected)
            if self._last.get(scope) != style:
                self._last[scope] = style
                base = {"background_color": COLORS[state], "border_radius": 4,
                        "border_width": 2 if selected else 0, "border_color": p.CYAN}
                button.style = {"Button": base, "Button:disabled": base,
                                "Button:hovered": dict(base, border_width=2, border_color=p.WHITE),
                                "Button.Label": {"font_size": 14, "color": p.WHITE},
                                "Button.Label:disabled": {"font_size": 14, "color": p.WHITE}}
                button.enabled = state != "CHECKING"
            if button.text != text:
                button.text = text
            if alt:
                tip = "Show this scope on the proposed design."
            elif job and job.error:
                tip = job.error + "\nClick to retry."
            else:
                tip = ("All floors, including cross-floor pairs. Visibility does not limit the check."
                       + (f"\nRun #{job.serial}  /  REV {job.context['revision']}" if job else "")
                       + ("\nClick to run again." if job and job.report else ""))
            if button.tooltip != tip:
                button.tooltip = tip

    def start(self, scope, background):
        a = self.app
        if a._comparison or (background and (a.mode != "Inspect" or self.states[scope] == "CHECKING")):
            return
        a._leave_detail(restore=True)
        self.active = a._scope = scope
        self._display = a._report = None
        a.plant_label.text = ""
        a._list_rows([])
        try:
            job = self.jobs.submit(a.inspector, scope)
        except (ValueError, RuntimeError) as exc:
            self.records.pop(scope, None)
            self.failed(scope, str(exc))
            return
        self.records[scope] = job
        self.states[scope] = "CHECKING"
        self.draw()
        if background:
            import panel
            panel.scan_summary(a, "CHECKING", f"Checking   /   Run #{job.serial}",
                               SCOPE_NAMES[scope] + "   /   All floors, including cross-floor pairs")
            panel.layout(a)
        else:
            # Atomic post-commit refreshes and scripted calls need a result on return.
            self.accept(self.jobs.run(a.inspector, scope))

    def failed(self, scope, reason):
        import panel
        self.states[scope] = "REVIEW"
        self.draw()
        if scope == self.active:
            a = self.app
            panel.scan_summary(a, "REVIEW", "REVIEW   /   Check failed", SCOPE_NAMES[scope],
                               note=reason + "\nClick the scope to retry.")
            panel.layout(a)

    def accept(self, job):
        a, scope = self.app, job.scope
        if self.records.get(scope) is not job:
            return
        if not job.current(a.inspector):
            self.invalidate()
            return
        if job.error:
            self.failed(scope, job.error)
            return
        self.states[scope] = status(job.report)
        self.draw()
        if self.active == scope and not a._comparison:
            a.publish_scan(scope, job.report, a.inspector.snapshot)
            self._display = job
            self.timing(job)

    def timing(self, job):
        r = job.report
        elapsed = (perf_counter() - job.started) * 1000
        self.app.scan_time.text = (f"Run #{job.serial}   /   Check {r['inventory_ms']:,.2f} ms"
                                   f"   /   Detail {r['detail_ms']:,.2f} ms\n"
                                   f"Total {elapsed:,.1f} ms including queue and UI")
        self.app.scan_time.visible = True

    def tick(self, event):
        # A UI frame has elapsed since publication. Stop timing here, even when
        # a later scan finishes while the user is reading a different scope.
        if self._display:
            job, self._display = self._display, None
            if job is self.records.get(self.active) and job.current(self.app.inspector):
                self.timing(job)
        if "CHECKING" in self.states.values():
            for job in self.jobs.poll():
                self.accept(job)
            self.draw()
        if self.app._return_row:
            self.app.restore_row_scroll()
