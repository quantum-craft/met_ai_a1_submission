"""The interview demo in an NVIDIA Omniverse (Isaac Sim) window.

Run from the project root with Isaac Sim's own Python:

    C:\\isaacsim\\python.bat examples\\interview\\app.py
    C:\\isaacsim\\python.bat examples\\interview\\app.py --scenario injected
    C:\\isaacsim\\python.bat examples\\interview\\app.py --plant examples\\plants\\workshop.json
    C:\\isaacsim\\python.bat examples\\interview\\app.py --selftest out_dir

Move checks a path and a target. Layout only tests the proposed design endpoint.
Inspection and measurement use revision-bound snapshots. The USD scene is
display-only and never supplies poses for a collision decision.

``--selftest`` drives the same callbacks the buttons call, saves a screenshot after each
step and prints ``SELFTEST OK`` at the end.  It checks that the window works; the numbers
themselves are pinned in tests/test_interview.py, without a window.

Panel controls use English. On Windows, an installed Chinese font also renders
plant names and IDs in the Kit panel.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import math
import os
import sys
import time

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
source = parser.add_mutually_exclusive_group()
source.add_argument("--plant", metavar="FILE", help="Open a validated plant JSON file")
source.add_argument(
    "--scenario",
    default="move",
    choices=("clean", "injected", "move", "instrument", "review"),
)
parser.add_argument(
    "--size", default="L", choices=("L",), help="fixed interview layout"
)
parser.add_argument(
    "--render-scale",
    type=float,
    choices=(0.5, 0.75, 1.0),
    default=1.0,
    help="fraction of viewport pixels per axis, e.g. 0.75 for a smaller GPU",
)
parser.add_argument(
    "--selftest",
    metavar="DIR",
    help="run the scripted check, save screenshots to DIR, exit",
)
parser.add_argument("--check-workflow", action="store_true",
                    help="Run headless checks with Kit-local input events and no desktop cursor.")
parser.add_argument("--check-panel", metavar="DIR", help="Run isolated panel checks and capture screenshots.")
parser.add_argument("--test-dpi", type=float, choices=(1., 1.25, 1.5))
parser.add_argument("--test-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
parser.add_argument("--kit-child", action="store_true", help=argparse.SUPPRESS)
args = parser.parse_args()
if args.check_panel:
    args.check_workflow = True
if (args.test_dpi or args.test_size) and not args.check_workflow:
    parser.error("Test dimensions require a headless check")
test_width, test_height = args.test_size or (1360, 980)
if args.check_workflow:
    if args.selftest or args.plant:
        parser.error("--check-workflow uses its own test plants")
    args.scenario = "injected"

if args.plant:
    args.plant = os.path.abspath(args.plant)
    if args.selftest and not args.kit_child:
        parser.error("--selftest uses its own disposable plants. Run it without --plant.")
if args.selftest and not args.kit_child:
    from check_gui import run_checked

    sys.exit(run_checked(args.selftest, args.scenario, args.render_scale))

from isaacsim import (
    SimulationApp,
)  # noqa: E402  (must be created before any omni import)

# One interactive viewport, no independently clocked sensors. On Isaac Sim 6.2
# multi-tick retained memory even for A -> B -> A, and NGX retained memory
# across *distinct* sizes. Use two light bounces to reduce noise without DLSS.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit_fonts import font_options  # noqa: E402

with font_options() as font_args:
    kit = SimulationApp(
        {
            "headless": args.check_workflow,
            "hide_ui": False,
            "max_bounces": 2,
            "extra_args": [
                *font_args,
                "--/rtx/hydra/supportMultiTickRate=false",
                "--/ngx/enabled=false",
                *(["--/app/settings/persistent=false", f"--/app/window/width={test_width}",
                   f"--/app/window/height={test_height}"] if args.check_workflow else []),
                *([f"--/app/window/dpiScaleOverride={args.test_dpi}"] if args.test_dpi else []),
            ],
        }
    )

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.kit.renderer_capture  # noqa: E402
import omni.ui as ui  # noqa: E402
import omni.usd  # noqa: E402
from omni.kit.viewport.utility import (
    capture_viewport_to_file,
    get_active_viewport_window,
)  # noqa: E402
from omni.kit.viewport.utility.camera_state import ViewportCameraState  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))

import controller as ctl  # noqa: E402
import usd_view  # noqa: E402
from fabclash import fab  # noqa: E402
import fabclash as fc  # noqa: E402
import panel  # noqa: E402
import presentation as present  # noqa: E402
from framing import gap_frame, region_frame  # noqa: E402
import inspection  # noqa: E402
import repairs  # noqa: E402
import motion  # noqa: E402
from move_controls import MoveControls  # noqa: E402
from workflow import Workflow, building_key
from inspect_results import Results, SCOPE_NAMES
from scan_panel import ScanPanel
from edit_workflow import EditWorkflow  # noqa: E402
from kit_backend import load_backend  # noqa: E402

# What the panel offers per scenario.  Offsets are millimetres from the home pose.
PANEL = {
    "external": dict(presets=(), slider=1),
    "clean": dict(presets=(), slider=0),
    "injected": dict(presets=(0, 1000, 4000), slider=4000),
    "move": dict(presets=(50, 180, 190, 210, 215, 1000), slider=1000),
    "instrument": dict(presets=(100, 199, 200, 900), slider=1000),
    "review": dict(presets=(0.4, 200), slider=300),
}
# Bookmarks belong only to explicit, standalone demonstration fixtures.
VIEWS = {
    "move": {
        "Under the slab": ((128.6, 68.2, 20.6), (133.6, 75.2, 23.6), None),
        "Machine from above": ((125.0, 65.5, 33.0), (132.5, 75.5, 24.5), 27.5),
    },
    "instrument": {
        "Instrument": ((57.5, 4.5, 17.0), (53.0, 12.0, 7.0), 10.3),
    },
    "review": {"Boxes": ((2.4, -3.6, 2.6), (0.5, 0.0, 0.4), None)},
}
TARGET_LOOK = {
    "CLEAR": "clear",
    "ACCEPTED": "clear",
    "BLOCKED": "blocked",
    "REVIEW": "review",
}


def log(*parts):
    print("[app]", *parts, flush=True)


class App(Workflow, EditWorkflow):
    def __init__(self):
        t0 = time.perf_counter()
        self.demo = ctl.Demo(args.size, keep_geometry=True, plant=args.plant)
        log(f"plant '{args.plant or args.size}' ready in {time.perf_counter() - t0:.2f} s")
        self.stage = omni.usd.get_context().get_stage()
        # A stray click in the 3D view must not select (and outline) the whole plant.
        omni.usd.get_context().set_pickable("/", False)
        # A light at the camera: the plant is a closed building, a sky light would leave the inside black.
        # Its default intensity (3000) bleaches every colour to pastel; 400 was chosen by eye from four tries.
        carb.settings.get_settings().set("/rtx/useViewLightingMode", True)
        carb.settings.get_settings().set("/rtx/viewLighting/intensity", 400.0)
        self.view = usd_view.PlantView(self.stage)
        self.viewport_window = get_active_viewport_window()
        self.viewport = self.viewport_window.viewport_api
        # The API can resize on every frame, bypassing the widget's mouse-up delay.
        # Give the widget sole ownership of sizing, including docking and DPI changes.
        self.viewport.fill_frame = False
        resize = "/exts/omni.kit.widget.viewport/resize/"
        carb.settings.get_settings().set(resize + "waitForMousePaused", 0)
        carb.settings.get_settings().set(resize + "waitForMouseUp", True)
        camera = UsdGeom.Camera(self.stage.GetPrimAtPath(self.viewport.camera_path))
        self._lens = camera.GetFocalLengthAttr()
        self._focal, self._aperture = (
            self._lens.Get(),
            camera.GetHorizontalApertureAttr().Get(),
        )
        self.overlay = usd_view.Overlay(self.viewport_window)
        self.reply = self.accepted = None
        self._quiet = self._detail = self._editing = False
        self._slider_cancelled = False
        self._column = False
        self._comparison = self._return_camera = self.selected_row = None
        self._drag_from = 0.
        self.mode = ""
        self._last_edit = "Move"
        self._last_pages = {}
        self.rows = []
        self._rows_token = self._return_row = self._pair_token = None
        self._sync_order = False
        self.init_workflow()
        self._scope = "all"
        self.frame = None
        self.backend_error = ""
        try:
            md = load_backend(ROOT)
            log("Mesh64 ready", md.__file__, "Kit NumPy", np.__version__)
        except (ImportError, RuntimeError, OSError) as error:
            self.backend_error = f"Volume unavailable. {error}"
            log(self.backend_error)
        self.inputs = MoveControls(self)
        panel.build(self)
        self._panel_update = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            lambda _: panel.reflow(self), name="fabclash panel resize")
        self.scans = ScanPanel(self)
        if args.plant:
            self._mount(False, "Inspect")
        else:
            self.open(args.scenario)
        self.inputs.keys.install()

    def dock(self):
        """Put the panel left of the viewport and close the panes the demo does not use."""
        for name in ("Content", "Console", "Stage", "Property", "Render Settings"):
            ui.Workspace.show_window(name, False)
        target = ui.Workspace.get_window("Viewport")
        if target:
            self.window.dock_in(target, ui.DockPosition.LEFT, 0.34)

    # ------------------------------------------------------------------ scenarios and views
    @property
    def placing(self):
        return self.mode in ("Move", "Layout")

    def _capture(self, mode=None):
        self.scans.invalidate(reload=mode is not None)
        self.inspector = inspection.Inspector(self.demo)
        self.motion = motion.Motion(self.demo, self.inspector.snapshot, layout=(mode or self.mode) == "Layout")
        self.frame = None

    def open_subject(self, name):
        """Scenario buttons intentionally reset the plant, keeping the selected edit mode."""
        self.open(name, placement=self.mode)

    def reset_scenario(self):
        sc = self.demo.scenario
        if self.free_edit:
            # A general selection never turns into the predefined slider exercise.
            anchor = sc.anchor
            self.demo.reset()
            self.demo.select_object(anchor)
            self._mount(False, self.mode, free=True)
        else:
            self.open_subject(sc.name)

    def open(self, name, *, placement=None):
        started = time.perf_counter()
        previous = self.demo.scenario
        sc = self.demo.open(name)
        if name == "injected" and placement:
            try:
                self.demo.select_stair_machine()
            except ValueError:
                # A changed example may have several eligible subjects or none.
                placement = "Pick"
        # Only an unchanged original instancer can be reused on a scenario reset.
        same = (not sc.external and not self._column and previous is not None and previous.name == name
                and previous.subject == sc.subject and previous.editor.revision == 0)
        self._mount(same, placement or ("Move" if sc.subject else "Inspect"))
        log(f"scenario '{name}' open in {time.perf_counter() - started:.2f} s")

    def _mount(self, same, mode, *, reselect=False, edit_eye=None, free=False):
        sc = self.demo.scenario
        name = sc.name
        key = building_key(self.demo)
        self.compare_ui.reset()
        self.measure_ui.reset(keep_edit=reselect)
        self.batch.invalidate()
        keep_view = (not reselect and not self._column and key is not None
                     and key == self._building and mode == "Inspect" and not self.placing)
        if self.located_id is not None:
            self.view.clear_locator()
            self._camera(*self._locator_camera)
            self.located_id = self._locator_camera = None
        if keep_view:
            pose = self._return_camera or self.camera_pose()
            cut, floor = self.view.cut_height, self.floor_controls.source_index
        self._building = key
        self.overlay.remove_rail()
        self.overlay.clear()
        self._column = self._detail = self._editing = False
        self._comparison = self._return_camera = self.selected_row = None
        self._scope = "all"
        self.inputs.reset()
        self.cuda_button.enabled = True
        self._capture(mode)
        if reselect:
            self.view.reselect(sc)
        elif same:
            self.view.model = sc.model
            self.view.clear_inspection()
            self.view.alternative(None)
            self.view.isolate(False)
            self.view.set_poses("committed", self.demo.poses())
        else:
            self.view.load(sc)
        if not reselect:
            self._last_pages.clear()
            self._last_edit = "Move"
            warning = sc.plant.precision_warning if sc.external else ""
            self.import_notice.text = warning
            self.import_notice.visible = bool(warning)
            self.tools.reset()
            self.batch.reset()
            self.column_example.collapsed = True
            if not keep_view:
                self.volumes.model.set_value(sc.external)
            self.advanced_ids.collapsed = True
            self.measure_side = "a"
        else:
            self.tools.finder.collapsed = True
        self.view.show_volumes(self.volumes.model.as_bool)
        omni.usd.get_context().set_pickable("/", False)
        self.reply = self.accepted = None
        self.end_button.enabled = self.slider.enabled = bool(sc.subject)
        self.replay_button.enabled = False
        self.rule_button.enabled = name == "move"
        settings = PANEL[name]
        self.edit_eye = edit_eye
        self.free_edit = bool(sc.subject and (sc.external or reselect or free))
        self.rail_button.visible = not self.free_edit
        if self.free_edit:
            settings = dict(presets=(), slider=1)
            self.inputs.handles = True
        self._quiet = True
        self.slider.max = float(max(settings["slider"], 1))
        self._set_slider(0.)
        self.examples.collapsed = self.key_tools.collapsed = self.technical.collapsed = True
        self.preset_buttons.clear()
        self.preset_buttons.visible = bool(settings["presets"])
        with self.preset_buttons:
            for mm in settings["presets"]:
                ui.Button(f"{mm:g}", clicked_fn=lambda v=mm: self.go(float(v)))
        self.floor_controls.reset()
        if sc.subject:
            self.primary_box = self._box(sc.anchor)
            boxes = [self._box(i) for i in self.demo.members()]
            lo, hi = np.min([lo for lo, _ in boxes], axis=0), np.max([hi for _, hi in boxes], axis=0)
            self._subject_box = lo, hi
            self.overlay.rail((lo + hi) * .5, sc.axis, self.slider.max / ctl.MM,
                              self._rail_dragged, on_release=self._settle)
            self.overlay.handle(0., "drag me")
        if not reselect:
            self._set_pair()
        self._mode(mode)
        self._clear_results()
        self._show(None)
        if self.free_edit and self.placing:
            self.inputs.select()
        elif sc.subject and self.placing:
            self.drag_view()
        elif keep_view:
            self.view.cut_above(cut)
            self.floor_controls.restore(cut, floor)
            self._camera(*pose)
            self.refresh_view()
        else:
            self.show_outside()

    def _mode(self, name):
        if self.mode == "Inspect" and name != "Inspect":
            self.scans.leave()
        self.measure_ui.stop_pick()
        if self.mode == "Measure" and name != "Measure":
            self.batch.invalidate()
        if self.mode != name and (self.mode == "Measure" or self.placing):
            self.view.clear_background()
        sc = self.demo.scenario
        self.view.editing_subject(name in ("Move", "Layout"))
        panel.mode(self, name)
        self.scenario_label.text = f"{sc.title}   /   {len(sc.model):,} objects"
        if name == "Pick":
            self.scenario_label.text += "   /   Choose a movable object"
        if name == "Move":
            self.scenario_label.text += f", {len(self.demo.members())} of them move"
        if name == "Layout":
            self.scenario_label.text = f"Layout   /   {sc.title}   /   Path not checked. Support area not verified."
        self.scenario_label.tooltip = self.scenario_label.text
        self.rev_badge.text = f"REV  {self.demo.revision}   "
        self.offset_label.text = f"Home offset (mm)   /   {sc.name}   /   {len(sc.subject)} linked"
        self.alert.text = self.backend_error
        self.view_buttons.clear()
        bookmarks = VIEWS.get(sc.name, {}) if self.placing and not self.free_edit else {}
        self.view_buttons.visible = self.placing
        with self.view_buttons:
            for label in bookmarks:
                short = {"Machine from above": "Top", "Under the slab": "Slab"}
                ui.Button(short.get(label, label), clicked_fn=lambda v=label: self.look(v)).tooltip = label
            if self.placing:
                ui.Button("Focus edit" if self.free_edit else "Drag view", clicked_fn=self.drag_view)
        if self.placing:
            self._last_edit = name
            if self.motion.layout != (name == "Layout"):
                self.motion.cancel()
                self.motion = motion.Motion(self.demo, self.inspector.snapshot, layout=name == "Layout")
                self.accepted = None
                self.replay_button.enabled = False
            self.inputs.sync()
        else:
            self.inputs.paint()
        self.picture_label.text = (
            f"FP64 measurements. Static display rounding up to {self.view.display_error_mm * 1000:.1f} um. "
            + ("External plant. Rigid groups use their declared roots." if sc.external
               else "Synthetic plant: positive components checked separately.") if sc.name != "review"
            else "Contact may be allowed. A REVIEW path cannot be committed."
        )
        if name == "Layout" and sc.name == "review":
            self.picture_label.text = "Contact policy: 0.5 mm depth tolerance. No positive-volume audit."

    def _clear_results(self):
        self.layout_label.text = self.plant_label.text = self.legend_label.text = ""
        self._list_rows([])
        self.compare_button.enabled = False
        self.original_button.enabled = self._comparison is not None
        panel.scan_summary(self, "READY", "READY", "Choose a scope to run a check.")
        panel.layout(self)

    def open_scan(self, name, *, background=False):
        self.open(name)
        self.check_plant(background=background)

    def enter_edit(self):
        if self.placing:
            self.tools.finder.collapsed = False
            return
        if self._comparison:
            self.alert.text = "Finish or cancel the comparison before editing."
            return
        if self._detail and not self._column:
            options = [k for k, c in enumerate(self.repair_choices()) if c.kind != "fixed"]
            if len(options) == 1:
                self.repair_side(options[0])
            elif options:
                self.alert.text = "Choose Edit A or Edit B below Location."
            else:
                self.alert.text = "This pair is fixed. Go Back to find another object."
            return
        if self.located_id is not None:
            self.edit_body(self.located_id)
            return
        if self.mode == "Measure" and not self._column:
            choices = [i for i in self.measure_picks.values() if i is not None
                       and 0 <= i < len(self.demo.scenario.model) and repairs.choice(self.demo, i).kind == "move"]
            if len(choices) == 1:
                self.edit_body(choices[0])
                return
            if choices:
                self.tools.finder.collapsed = False
                self.alert.text = "Measure the pair, then choose Edit A or Edit B."
                return
        if not self.demo.scenario.subject:
            self.switch_mode("Pick")
        else:
            self.switch_mode(self._last_edit)

    def switch_mode(self, name, *, background=False):
        if name == self.mode:
            return
        self._restore_plant()
        self.cancel()
        if name in ("Move", "Layout") and not self.demo.scenario.subject:
            name = "Pick"
        self.tools.finder.collapsed = name != "Pick" and not (name == "Measure" and not self.pair_ready)
        self._mode(name)
        if name == "Inspect":
            self.check_plant(background=background)
        elif name == "Measure" and self.pair_ready:
            self.measure_ids()

    def _restore_plant(self):
        self._leave_detail(restore=True)
        if self._column:
            self._column = False
            self.view.load(self.demo.scenario)
            self.view.set_poses("committed", self.demo.poses())
            self.view.show_volumes(self.volumes.model.as_bool)
            self.floor_controls.reset()
            cut, source, camera = self._column_return
            self.view.cut_above(cut)
            self.floor_controls.restore(cut, source)
            self._camera(*camera)
            self._mode(self.mode)
        if self._comparison is not None:
            self._comparison = None
            self.view.alternative(None)
            self.original_button.enabled = False
            self.cuda_button.enabled = True
            self.layout_label.text = ""

    def _leave_detail(self, restore=False):
        self.return_from_locator()
        if not self._detail:
            return
        self._detail = False
        self._pair_token = None
        self.measure_ui.stop_pick()
        self.selected_row = self._poses = None
        self.compare_button.enabled = False
        self.view.clear_inspection()
        self.view.isolate(False)
        panel.layout(self)
        self.overlay.clear()
        self.inputs.paint()
        self.legend_label.text = ""
        if restore and self._return_camera is not None:
            self._camera(*self._return_camera)
        self._return_camera = None
        if self.placing:
            self._show(self.reply)
            if self.frame:
                self._end_summary(self._detail_state)
        else:
            self.pair_label.text = ""

    def back(self):
        if self._comparison and "pipe" in self._comparison:
            self.original()
        elif self._column:
            self._restore_plant()
            self.tools.finder.collapsed = self.pair_ready
        else:
            current = self.results.position(self.selected_row) if self.pair_bar.visible else None
            self._leave_detail(restore=True)
            if current is not None:
                k, page = self.results.at(current)
                if page != self.page_no:
                    self.go_page(page)
                outer, inner, old_page = self._list_scroll
                self._return_row = (k, outer, inner if old_page == page else 0, 0)
                for i, button in self.visible_buttons.items():
                    button.style = {
                        "Button": {"background_color": panel.ACTIVE if i == k else panel.IDLE},
                        "Button.Label": {"alignment": ui.Alignment.LEFT, "font_size": 13}}

    def restore_row_scroll(self):
        """Wait for Kit to lay out both nested scroll panes after returning from a pair."""
        k, outer, inner, step = self._return_row
        button = self.visible_buttons.get(k)
        if self._detail or not button or not self.list_box.visible:
            self._return_row = None
            return
        if step == 1:
            self.scroll.scroll_y = outer
            self.rows_frame.scroll_y = inner
        elif step in (3, 5, 7):
            # Finish the nested list first. A last row can be fractionally
            # clipped by DPI rounding even at scroll_y_max.
            pane = self.rows_frame if step == 3 else self.scroll
            y = button.screen_position_y - pane.screen_position_y
            overflow = y + button.computed_height - pane.computed_height
            if y < 0 or overflow > 0:
                delta = y - 2 if y < 0 else overflow + 2
                pane.scroll_y = max(0., min(pane.scroll_y + delta, pane.scroll_y_max))
        self.window.frame.invalidate_raster()
        self._return_row = (k, outer, inner, step+1) if step < 8 else None

    def frame_plant(self, ids=None, **kwargs):
        w, h = self.viewport.resolution
        return self.view.frame(ids, aspect=(w/h if h and w else 1.),
                               fov_ratio=self._aperture / self._focal, **kwargs)

    def camera_pose(self):
        camera = ViewportCameraState(str(self.viewport.camera_path), self.viewport)
        return tuple(camera.position_world), tuple(camera.target_world), self._lens.Get()

    def look(self, label):
        if label == "Outside":
            self.show_outside()
            return
        eye, target, cut = VIEWS[self.demo.scenario.name][label]
        self._leave_detail()
        self.set_cut(cut)
        self._camera(eye, target)

    def drag_view(self):
        """A camera placed for dragging: square to the rail, with the rail across the picture.

        In the other views one metre of rail is 70 to 120 pixels long, too short to drag
        by hand.  This one looks from the side through a long lens, so the subject and the
        whole rail fill about three quarters of the width whatever their size.
        """
        sc = self.demo.scenario
        if self.free_edit:
            self._leave_detail()
            self.inputs.select()
            return
        bookmarks = VIEWS.get(sc.name, {})
        eye = next(iter(bookmarks.values()))[0] if bookmarks else self.camera_pose()[0]
        cut = min((c for _, _, c in bookmarks.values() if c is not None),
                  default=float(self._subject_box[1][2]) + .1)
        if self.inputs.rail_value() is None:
            self._leave_detail()
            self.inputs.focus()
            return
        if not self.inputs.dirty and self.inputs.handles:
            self.inputs.handles = False
            self.inputs.coords.lock = None
            self.inputs.sync()
        lo, hi = self._subject_box
        length = self.slider.max / ctl.MM
        middle = 0.5 * (lo + hi) + sc.axis * (0.5 * length)
        side = np.cross([0.0, 0.0, 1.0], sc.axis)  # horizontal, square to the rail
        if (np.asarray(eye, dtype=float) - middle) @ side < 0:
            side = -side  # prefer the side the scenario's first view looks from
        extent = hi - lo
        aspect = self.viewport.resolution[0] / max(1, self.viewport.resolution[1])
        width = max(1.3 * (abs(extent @ sc.axis) + length), 1.15 * aspect * np.linalg.norm(extent))  # what the picture should span
        distance = max(2.2 * width, 0.5 * abs(extent @ side) + 1.5)
        self._leave_detail()
        self.set_cut(cut)
        # Look down from one side or the other, steeper if something stands in the way.
        # The aim point is the top of the subject, so that the floor it stands on does not count.
        top = np.array([middle[0], middle[1], hi[2]])
        choices = []
        for degrees in (35.0, 50.0, 65.0):
            for sign in (1.0, -1.0):
                up = np.radians(degrees)
                place = (
                    middle
                    + sign * side * (distance * np.cos(up))
                    + np.array([0.0, 0.0, distance * np.sin(up)])
                )
                choices.append((self.view.blockers(place, top), degrees, -sign, place))
        blocked, degrees, _, place = min(choices, key=lambda c: c[:3])
        log(
            f"drag view: {degrees:.0f} degrees down from {place.round(1).tolist()}, {blocked} objects in the way"
        )
        self._camera(place, middle, focal=self._aperture * distance / width)

    def _camera(self, eye, target, focal=None):
        """Aim the viewport camera. Drag and gap views can request a different focal length."""
        # The viewport camera lives in the session layer, which outranks the layer the plant is written to.
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self._lens.Set(float(self._focal if focal is None else focal))
        state = ViewportCameraState(str(self.viewport.camera_path), self.viewport)
        state.set_position_world(Gf.Vec3d(*map(float, eye)), True)
        state.set_target_world(Gf.Vec3d(*map(float, target)), True)

    # ------------------------------------------------------------------ whole plant
    def check_plant(self, scope="all", *, background=False):
        alt = self._comparison
        if not alt:
            self.scans.start(scope, background)
        elif "pipe" not in alt:
            self._leave_detail(restore=True)
            self._scope = scope
            self.scans.leave()
            self.publish_scan(scope, alt["report" if scope == "all" else "structure_report"], alt["snapshot"])

    def publish_scan(self, scope, report, snapshot):
        alt = self._comparison
        self._report = report
        label = SCOPE_NAMES[scope]
        summary = (f"{report['objects']:,} objects, {self.demo.scenario.model.summary()['world_triangles']:,} triangles"
                   if scope == "all" else f"{report['objects']:,} objects")
        self.plant_label.text = (
            f"{label}    /    {report['pose_kind']}\n{summary}\n"
            f"{report['possible_pairs']:,} possible pairs\n"
            f"{report['candidates']:,} of them reached the exact query\n"
            f"{len(report['rows'])} reported pairs    |    {report['pending_count']} pending    |    "
            f"{report['bounded_volume_count']} volume bounds\n"
            f"Policy rows    /    {'complete' if report['complete'] else 'REVIEW'}"
        )
        if report["asset_issues"]:
            self.plant_label.text += "\n" + str(report["asset_issues"])[:1024]
        panel.scan_report(self, label, report)
        self._list_rows(report["rows"], snapshot, label, remember=not alt)
        panel.layout(self)
        self.original_button.enabled = bool(alt)
        log("plant check", scope, len(self.rows), "reported pairs", report["complete"])

    def repair_choices(self):
        if self._comparison or self._column or not self._detail:
            return ()
        if self.mode == "Measure":
            r = self.selected_row
            if r and all(r[k] == v for k, v in self.inspector.snapshot.context().items()):
                return tuple(repairs.choice(self.demo, r[k]) for k in ("a", "b"))
        if self.mode == "Inspect":
            return repairs.choices(self.demo, self.selected_row)
        return ()

    def repair_side(self, side):
        """Dispatch by live permission, never by a suggested displacement."""
        picks = self.repair_choices()
        if not picks or picks[side].kind == "fixed":
            return
        pick, row = picks[side], self.selected_row
        if pick.kind == "restore":
            if self.mode == "Inspect":
                self.preview_restore(pick.body)
            else:
                self.alert.text = "Restore a pipe run from the committed Inspect list."
            return
        eye = self._outside_pair(row, side)
        self.edit_body(pick.body, layout=True, row=row if self.mode == "Inspect" else None, eye=eye)

    def edit_body(self, body, *, layout=None, row=None, eye=None):
        if layout is None:
            layout = self.mode == "Layout"
        if self.inputs.busy or self.inputs.dirty or self.frame or self._comparison:
            self.alert.text = "Finish or cancel the current draft first."
            return
        pick = repairs.choice(self.demo, body)
        if pick.kind != "move":
            self.alert.text = pick.note
            return
        self.measure_ui.stop_pick()
        self._restore_plant()
        self.cancel()
        if row is None:
            self.demo.select_object(body)
        else:
            self.demo.select_conflict(row, body)
        self._mount(False, "Layout" if layout else "Move", reselect=True, edit_eye=eye)

    def preview_restore(self, body):
        """Show the corrected contact pair, keeping all member poses read-only."""
        try:
            alt = repairs.pipe_preview(self.demo, self.inspector.snapshot, self.selected_row, body)
            sn = alt["snapshot"]
            row = fc.measure_interference(sn, *alt["pair"])
            if not row["complete"] or row["verdict"] != "CLEAR":
                raise ValueError("The proposed pipe clearance needs review.")
        except (RuntimeError, ValueError) as error:
            self.alert.text = f"REVIEW    /    {error}"
            return
        self._leave_detail(restore=True)
        self.scans.leave()
        self._comparison = alt
        self.cuda_button.enabled = False
        self.original_button.enabled = True
        self.view.alternative(alt["poses"])
        self._inspect(sn, row)
        if not self._detail:
            self._restore_plant()
            self.check_plant(self._scope)
            return
        shift = (alt["poses"][body][:3, 3] - self.demo.pose(body)[:3, 3]) * ctl.MM
        self.layout_label.text = (
            f"PREVIEW   /   Reference design   /   {len(alt['poses'])} pipe parts   /   Path not checked\n"
            f"#{body}    XYZ offset (mm)    " + " / ".join(f"{v:.3f}" for v in shift)
            + f"\nWhole plant    {alt['before_count']} -> {alt['after_count']} violations")

    def commit_restore(self):
        alt = self._comparison
        if not (alt and "pipe" in alt and self.mode == "Inspect" and self._detail):
            return
        try:
            members = repairs.commit_pipe(self.demo, alt)
        except (RuntimeError, ValueError) as error:
            self.alert.text = f"REVIEW    /    {error}"
            return
        self.view.refresh_placements(self.demo.scenario, members)
        self._restore_plant()
        self._capture()
        self._mode("Inspect")
        self._show(None)
        self.check_plant(self._scope)
        self.alert.text = (f"Restored {len(members)} parts of run #{alt['pipe']}    /    REV {self.demo.revision}"
                           f"    /    {alt['before_count']} -> {len(self.rows)} violations")
        log("assembly restored", self.alert.text)

    def compare_layout(self):
        if not self._can_compare():
            return
        pair = self.selected_row["a"], self.selected_row["b"]
        result = self.inspector.compare(pair)
        self._leave_detail(restore=True)
        self._comparison = result
        self.cuda_button.enabled = False
        self.view.alternative(result["poses"])
        self.check_plant(self._scope)
        self.layout_label.text = (
            f"{result['target_id']}   /   End pose only - path not checked\n"
            f"All {result['before_count']} -> {result['after_count']}   |   Equipment x building "
            f"{result['before_structure']} -> {result['after_structure']}\n"
            f"Pair #{pair[0]} / #{pair[1]}. Original unchanged."
        )
        self.original_button.enabled = True
        # Keep both objects visible in the proposed positions, even when the
        # scoped violation list is now empty.
        sn = result["snapshot"]
        self._inspect(sn, fc.measure_interference(sn, *pair))
        log("alternative", self.layout_label.text)

    def original(self):
        if self._comparison is None:
            return
        pair = self._comparison["pair"]
        self._restore_plant()
        self.check_plant(self._scope)
        for i, r in enumerate(self.rows):
            if (r["a"], r["b"]) == pair:
                self.show_row(i)
                break

    def _can_compare(self):
        r = self.selected_row
        return bool(self.mode == "Inspect" and r and self._comparison is None
                    and r["pose_kind"] == "committed"
                    and self.inspector.reference_body((r["a"], r["b"])) is not None)

    def compare_cuda(self):
        if self._comparison:
            return
        self._leave_detail(restore=True)
        self.scans.leave()
        self._scope = "all"
        self._list_rows([])
        c = self.demo.compare_cuda()
        if not c.available:
            panel.scan_summary(self, "REVIEW", "CUDA unavailable", "Use CPU checks.", note=str(c.reason))
            self.plant_label.text = (
                f"CUDA unavailable ({c.reason}). CPU checks remain available."
            )
            return c
        self.plant_label.text = (
            f"CPU only {c.cpu_ms:.2f} ms, CPU + CUDA filter {c.cuda_ms:.2f} ms\n(medians of {c.rounds} runs each, the same "
            f"{c.violations} violations every time)\n{c.candidates:,} candidate pairs: the GPU proved {c.proved_clear:,} far "
            f"enough apart,\n{c.sent_back:,} went back to the CPU in double precision"
        )
        panel.scan_summary(self, "UPDATED", "RESULTS MATCH", f"Whole plant   /   {c.violations} violations",
                           f"CPU {c.cpu_ms:.2f} ms    /    CUDA filter + CPU {c.cuda_ms:.2f} ms",
                           f"{c.candidates:,} candidates. Returned to CPU: {c.sent_back:,}")
        log(
            f"cuda: cpu {c.cpu_ms:.2f} ms, cuda {c.cuda_ms:.2f} ms, {c.violations} violations"
        )
        return c

    def _list_rows(self, rows, snapshot=None, label="", *, remember=False):
        """The callbacks capture a list generation and pair identity, never a row number alone."""
        self.rows = rows
        self._rows_snapshot = snapshot
        self._list_label = label
        self.filters.visible = snapshot is not None and len(rows) > 1
        # An empty zero-height auto-sized stack can consume the scroll pane in Kit.
        self.list_box.visible = bool(rows) and not self._detail and not self.inputs.dirty
        self._remember_page = remember
        self._return_row = self._pair_token = None
        saved = self._last_pages.get(self._scope) if remember and len(rows) > 1 else None
        category, search, number, order = saved or ("All", "", 1, 0)
        self.result_query.model.set_value(search)
        self.result_search.visible = snapshot is not None and len(rows) > 1
        self._sync_order = True
        try:
            self.sort_order.set_value(order)
        finally:
            self._sync_order = False
        self._category = category
        self.results = Results(rows, self.demo.scenario.model, category, search, order)
        self.go_page(number)
        if rows and not self.visible_buttons:
            self.reset_filter()

    def reset_filter(self):
        self.result_query.model.set_value("")
        self.filter_rows("All")

    def find_results(self):
        self.filter_rows(self._category)

    def show_bounds(self):
        if self._category == "Bounds":
            self.reset_filter()
        else:
            self.result_query.model.set_value("")
            self.filter_rows("Bounds")

    def sort_results(self, model):
        if not self._sync_order and hasattr(self, "results") and self.results.order != model.as_int:
            self.filter_rows(self._category, self.results.query)

    def filter_rows(self, category, query=None):
        if query is None:
            query = self.result_query.model.as_string
        self._category = category
        self.results = Results(self.rows, self.demo.scenario.model, category, query, self.sort_order.as_int)
        self.go_page(1)

    def go_page(self, number):
        category = self._category
        rows, snapshot = self.rows, self._rows_snapshot
        self._return_row = None
        indices = self.results.indices
        result = self.results.page(number)
        self.page_no = result.number
        if self._remember_page:
            self._last_pages[self._scope] = (category, self.results.query, self.page_no, self.results.order)
        if self.bounds_button.visible and rows and self._report:
            self.bounds_button.text = ("Back to all results" if category == "Bounds" else
                                       f"View volume upper bounds   ({self._report['bounded_volume_count']:,})")
        self.page_field.model.set_value(self.page_no)
        self.pager.visible = result.pages > 1
        self.prev_page.enabled = self.page_no > 1
        self.next_page.enabled = self.page_no < result.pages
        if self.selected_row and self.results.position(self.selected_row) is None:
            self._leave_detail(restore=True)
        self.rows_title.text = (f"{self._list_label}   /   {category}   /   {len(indices)} of {len(rows)} pairs"
                                if self._list_label else "")
        if result.pages > 1:
            self.rows_title.text += f"    /    Page {result.number} of {result.pages}"
        self.visible_buttons = {}
        for key, widget in self.filter_buttons.items():
            panel.highlight(widget, key == category)
        self.rows_frame.visible = bool(indices)
        self.rows_frame.height = ui.Pixel(min(220, 46 * len(result.items)))
        token = self._rows_token = object()
        self.rows_frame.clear()
        if not indices:
            return
        self.rows_frame.scroll_y = 0
        with self.rows_frame:
            with ui.VStack(spacing=3, height=0):
                for k in result.items:
                    r = rows[k]
                    button = ui.Button(
                        present.row_text(r, self.demo.scenario.model), height=40, enabled=snapshot is not None,
                        clicked_fn=lambda i=k, key=present.row_key(r): self.show_row(i, token, key),
                        style={"Button.Label": {"alignment": ui.Alignment.LEFT, "font_size": 13}},
                    )
                    self.visible_buttons[k] = button
                    button.tooltip = present.row_text(r, self.demo.scenario.model)
                    button.set_mouse_double_clicked_fn(
                        lambda _x, _y, b, _m, i=k, key=present.row_key(r):
                        self.show_row(i, token, key, close=True) if b == 0 else None)

    def show_row(self, k, token=None, key=None, close=False):
        if (token is not None and token is not self._rows_token) or self._rows_snapshot is None:
            return
        if k < 0 or k >= len(self.rows):
            return
        row = self.rows[k]
        if key is not None and key != present.row_key(row):
            return
        if self.mode == "Inspect" and self.results.position(row) is None:
            return
        self._inspect(self._rows_snapshot, row)
        if close:
            self.focus()

    def sync_pair_bar(self):
        self._pair_token = None
        r = self.selected_row
        pos = (self.results.position(r) if self.mode == "Inspect" and not self._column
               and self._rows_snapshot is not None and not (self._comparison and "pipe" in self._comparison)
               else None)
        self.pair_bar.visible = pos is not None
        if pos is None:
            return
        total = len(self.results.indices)
        self.pair_index.text = f"Pair {pos+1:,} / {total:,}"
        self.pair_index.tooltip = f"{self._list_label}   /   {self._category}   /   {self.results.query}"
        token = self._pair_token = object()
        for widget, delta in ((self.prev_pair, -1), (self.next_pair, 1)):
            widget.enabled = 0 <= pos + delta < total
            widget.set_clicked_fn(lambda d=delta: self.step_pair(d, token))

    def step_pair(self, delta, token=None):
        if (self._pair_token is None or (token is not None and token is not self._pair_token)
                or not self._detail or self.mode != "Inspect" or delta not in (-1, 1)
                or not self._rows_snapshot.is_current(self.demo.scenario.editor)):
            return
        pos = self.results.position(self.selected_row)
        step = self.results.at(pos + delta) if pos is not None else None
        if step is None:
            return
        k, page = step
        if page != self.page_no:
            self.go_page(page)
        self.show_row(k, self._rows_token, present.row_key(self.rows[k]))

    def _inspect(self, sn, row):
        source = sn.context()
        if not self._column:
            if not sn.is_current(self.demo.scenario.editor):
                return
            if source["pose_kind"] == "target" and not self.motion.is_current(source["target_id"]):
                return
            if source["pose_kind"] == "alternative" and (
                    not self._comparison or sn is not self._comparison["snapshot"]):
                return
        self.return_from_locator()
        self._return_row = None
        self.focus_note.visible = False
        if not self._detail:
            self._return_camera = self.camera_pose()
            if self.mode == "Inspect":
                self._list_scroll = (self.scroll.scroll_y, self.rows_frame.scroll_y, self.page_no)
        self.technical.collapsed = True
        self.overlay.clear()
        self.overlay.rail_visible(False)
        self.inputs.gizmo.clear()
        self.view.set_look("target", None)
        self.view.set_look("stop", None)
        self.view.clear_inspection()
        self.selected_row = self._poses = None
        self.measure_ui.stop_pick()
        self._detail = True
        self._show_overlap, self._only = True, False
        self._region = 0
        try:
            self._poses, self.selected_row = inspection.selected(sn, row)
        except (RuntimeError, ValueError, ImportError) as exc:
            self._leave_detail(restore=True)
            self.alert.text = f"REVIEW    /    {exc}"
            return
        self.alert.text = self.backend_error
        if not self._column and source["pose_kind"] == "committed" and self.mode == "Inspect":
            self._set_pair(row["a"], row["b"])
        self._paint_selection()
        self.focus(close=False)

    def _paint_selection(self):
        r = self.selected_row
        if r is None:
            return
        has_mesh = bool(r.get("intersection_mesh") and r["complete"])
        self.view.inspection(self._poses, r, show=self._show_overlap, only=self._only, region=self._region)
        self.focus_button.enabled = present.camera_for(r) is not None
        self.only_button.text = "Show pair" if self._only else "Overlap only"
        self.show_button.text = "Hide overlap" if self._show_overlap else "Show overlap"
        self.show_button.enabled = self.only_button.enabled = has_mesh
        self.region_button.enabled = has_mesh and len(r["regions"]) > 1
        self.compare_button.enabled = self._can_compare()
        self.overlay.clear()
        self.pair_label.text = present.detail_text(r, self._region)
        panel.paint_detail(self)
        self.legend_label.text = "Overlap only" if self._only else "A blue   /   B yellow"
        if self.mode == "Inspect" and not self.actions.visible and not self._comparison:
            self.legend_label.text += "   /   Inspect only"
        if not r["complete"]:
            self.legend_label.text = "REVIEW   /   No verified marker"
            return
        if has_mesh and r["regions"]:
            part = r["regions"][self._region]
            if self._show_overlap:
                self.legend_label.text += ("   /   Bright red active   /   Dark red others" if len(r["regions"]) > 1
                                           else "   /   Red overlap") + "   /   White interior point"
                if not self._only:
                    self.legend_label.text += ("\nTry Overlap only to see the intersection separately."
                                               if r.get("display_issue") else "\nHide overlap to see full A and B.")
                self.overlay.marker(part["point_m"], f"Region {self._region+1}/{len(r['regions'])}   "
                                    f"{present.volume(part['overlap_m3'])}")
        elif r.get("pa_m") is not None and r.get("surface_gap_m") is not None:
            color = (.24, .93, .56) if r["verdict"] == "CLEAR" else (1., .73, .19)
            gap = present.display_gap(r["surface_gap_m"])
            if r.get("shortfall_m"):
                gap += "   SHORT " + present.display_gap(r["shortfall_m"])
            if r["point_kind"] == "contact":
                self.overlay.marker(r["pa_m"], gap)
            else:
                self.overlay.measure(r["pa_m"], r["pb_m"], gap, color,
                                     endpoints=self.mode == "Measure", tiny=0 < r["surface_gap_m"] < .001)

    def _outside_pair(self, row, side):
        """Look from the selected side so the larger object cannot fill the view."""
        i, j = row["a"], row["b"]
        if side:
            i, j = j, i
        dx, dy = (np.mean(self._box(i), axis=0) - np.mean(self._box(j), axis=0))[:2]
        length = math.hypot(dx, dy)
        if length < .05:
            return None
        return np.array([1.9 * dx - 1.1 * dy, 1.9 * dy + 1.1 * dx, 1.4 * length]) / length

    def _aim_pair(self, eye, target, focal=None):
        self._camera(eye, target, focal=focal)
        # Stacked transparent floors can still hide the subject. Only reveal
        # on explicit framing or a new selection, never on an opacity change.
        if self.view.background_mode == "ghost" and not self._only:
            if self.view.reveal is not None:
                self.view.reveal_pair(eye, self._poses)
            if self.view.blockers(eye, target):
                self.view.reveal_pair(eye, self._poses)
            self.refresh_view()

    def fit_pair_view(self):
        if self._detail and self._poses:
            self.focus_note.visible = False
            self._aim_pair(*self.frame_plant(poses=self._poses, direction=self.view_direction()))

    def view_direction(self):
        eye, target, _ = self.camera_pose()
        ray = np.subtract(eye, target)
        return ray / np.linalg.norm(ray) if np.linalg.norm(ray[:2]) > 1e-6 else np.array([1., -2., 1.])

    def focus(self, close=True):
        r = self.selected_row
        if not r:
            return
        self.focus_note.visible = False
        if r.get("regions") and r.get("intersection_mesh"):
            width, height = self.viewport.resolution
            frame = region_frame(self.view.model, self._poses, r, self._region,
                                 aspect=width/max(1, height), fov_ratio=self._aperture/self._focal,
                                 previous=self.camera_pose()[0], close=close, view=self.view, only=self._only)
            if frame is not None:
                eye, target, zoom, obscured = frame
                # Start with context for compact pairs. Keep the witness view
                # for tiny features in large structures and explicit Focus.
                if not close and not self._only and self.view.background_mode == "isolate":
                    pair_eye, center = self.frame_plant(poses=self._poses)
                    ratio = np.linalg.norm(pair_eye - center) * zoom / np.linalg.norm(eye - target)
                    if 1 < ratio < 8:
                        self._aim_pair(pair_eye, center)
                        return
                self._aim_pair(eye, target, focal=self._focal * zoom)
                if obscured and not self._only and self._show_overlap:
                    self.focus_note.text = "View partly obstructed. Try Overlap only."
                    self.focus_note.visible = True
                return
        if (self.mode == "Measure" and r.get("complete") and r.get("surface_gap_m")
                and r.get("pa_m") is not None and r.get("pb_m") is not None and not r.get("regions")):
            width, height = self.viewport.resolution
            frame = gap_frame(self.view.model, self._poses, r["pa_m"], r["pb_m"],
                              aspect=width/max(1, height), fov_ratio=self._aperture/self._focal,
                              previous=self.camera_pose()[0], close=close, view=self.view)
            if frame is not None:
                eye, target, zoom = frame
                self._camera(eye, target, focal=self._focal * zoom)
                return
        if not close and not self._column and not self._only:
            eye, target = self.frame_plant(poses=self._poses)
            # A tiny feature on a large body disappears at a whole-pair fit.
            # Cap the starting distance using the reported witness bounds.
            detail = present.camera_for(r) if r.get("regions") else None
            if detail is not None and np.linalg.norm(eye - target) > 4 * np.linalg.norm(detail[0] - detail[1]):
                eye, target = detail[1] + 1.6 * (detail[0] - detail[1]), detail[1]
            self._camera(eye, target)
            return
        camera = present.camera_for(r, close=close, region=self._region)
        if camera is not None:
            self._camera(*camera)

    def frame_edit(self):
        """After a typed displacement, keep both source and target on screen."""
        if not self.free_edit or not self.placing or self.frame is None:
            return
        delta = np.asarray(self.inputs.coords.mm) / ctl.MM
        old = np.asarray(self.demo.committed_xyz_mm()) / ctl.MM
        lo, hi = self.primary_box
        center = (lo + hi + delta + old) * .5
        diameter = max(hi - lo)
        radius = np.linalg.norm(np.abs(delta-old) + hi-lo) * .5 + diameter * .5
        w, h = self.viewport.resolution
        tangent = .5 * self._aperture / self._focal / max(1., w / max(1,h))
        ray = self.view_direction()
        distance = max(.2, radius * np.hypot(1., tangent) / tangent)
        self.set_cut(hi[2] + max(delta[2],old[2]) + .2 * diameter)
        self._camera(center + ray * distance / np.linalg.norm(ray), center)

    def isolate(self):
        self.measure_ui.set_mode("context" if self._isolate else "isolate")

    def toggle_intersection(self):
        self.focus_note.visible = False
        self._only, self._show_overlap = False, not self._show_overlap
        self._paint_selection()

    def intersection_only(self):
        self.focus_note.visible = False
        self._only, self._show_overlap = not self._only, True
        self._paint_selection()

    def next_region(self, delta=1):
        if self.selected_row and self.selected_row["regions"]:
            self._region = (self._region + delta) % len(self.selected_row["regions"])
            self._show_overlap = True
            self._paint_selection()
            self.focus()

    def measure_column(self, um):
        try:
            sc, sn, row = inspection.column(um)
        except (ValueError, TypeError, OverflowError) as exc:
            self.alert.text = f"Invalid column test    /    {exc}"
            return
        self._leave_detail(restore=True)
        if not self._column:
            self._column_return = self.view.cut_height, self.floor_controls.source_index, self.camera_pose()
        self._clear_results()
        for widget in self.column_buttons.values():
            panel.highlight(widget, False)
        for value, widget in self.column_buttons.items():
            panel.highlight(widget, value == um)
        self.gap_field.model.set_value(um)
        self._column = True
        self.view.load(sc)
        self.scenario_label.text = "Standalone column test    /    Plant unchanged"
        self.scenario_label.tooltip = self.scenario_label.text
        self.picture_label.text = "FP64 gap, in metres. The drawing cannot resolve a micrometre."
        self._inspect(sn, row)

    def measure_ids(self):
        self.measure_draft()
        self.tools.finder.collapsed = self.pair_ready
        a, b = self.id_a.model.as_int, self.id_b.model.as_int
        self._restore_plant()
        self._mode("Measure")
        for widget in self.column_buttons.values():
            panel.highlight(widget, False)
        self._clear_results()
        if len(self.demo.scenario.model) < 2:
            self.alert.text = "Measuring a pair requires at least two objects."
            return
        try:
            sn = self.inspector.snapshot
            row = self.inspector.measure_pair(a, b)
        except (RuntimeError, ValueError, TypeError, IndexError) as exc:
            self.alert.text = f"Invalid committed pair    /    {exc}"
            return
        self._inspect(sn, row)

    def _box(self, i):
        """World box of object i at its committed pose."""
        m = self.demo.scenario.model
        lo, hi = (np.asarray(v, dtype=float) for v in m.dims(m.mesh_names[m.mesh[i]]))
        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
        pose = self.demo.pose(i)
        world = corners @ pose[:3, :3].T + pose[:3, 3]
        return world.min(axis=0), world.max(axis=0)

    # ------------------------------------------------------------------ moving the subject
    def _set_slider(self, mm):
        self._quiet = True
        try:
            self.slider.model.set_value(float(mm))
        finally:
            self._quiet = False

    def _slider_began(self, _model):
        if self._quiet or not self.placing or not self.slider.enabled:
            return
        self._slider_cancelled = False
        self._editing = True
        self.commit_button.enabled = False
        if args.selftest:
            log("slider began", self.inputs.keys.focused())

    def _slider_ended(self, _model):
        if self._slider_cancelled:
            self._slider_cancelled = False
            if not self.inputs.dirty:
                self.inputs.sync()
            return
        if not self._editing:
            return
        self._editing = False
        self.inputs.sync()
        self._settle()

    def _slider_moved(self, model):
        if not self._quiet and not self._slider_cancelled and self.placing and self.slider.enabled:
            self.preview(model.as_float)

    def _rail_dragged(self, metres):
        if metres is None:
            self._drag_from = self.inputs.rail_value()
            self.commit_button.enabled = False
            return
        if self._drag_from is None:
            return
        mm = float(np.clip(self._drag_from + metres * ctl.MM, 0., self.slider.max))
        self.preview(mm)

    def preview(self, mm):
        if self.inputs.dirty:
            return
        previous = self.inputs.coords.um
        self.inputs.coords.set_mm(self.demo.rail_xyz_mm(mm))
        if (self.frame and self.inputs.coords.um == previous and not self.inputs.dirty
                and self.inputs.coords.mm == self.frame["xyz_mm"]
                and self.motion.is_current(self.frame["target_id"])):
            return
        self.preview_target()

    def preview_target(self):
        if not self.placing or self.compare_ui.side:
            return
        if self.measure_ui.side:
            self.measure_ui.stop_pick()
        if self.compare_ui.result is not None or self.compare_ui.info.text:
            self.compare_ui.reset()
        self._leave_detail(restore=True)
        self.commit_button.enabled = False
        self.plant_label.text = ""
        self.alert.text = self.backend_error
        self.inputs.sync()
        try:
            reply, self.frame = self.motion.preview_xyz(self.inputs.coords.mm)
        except (RuntimeError, ValueError) as exc:
            self.cancel()
            self.alert.text = f"REVIEW    /    {exc}"
            return
        self._show(reply)
        rows = self.frame["affected"]
        self._list_rows(rows, label=f"Pending   /   {self.frame['target_id']}")
        self._end_summary("Pending release")
        self.compare_ui.sync()
        self.measure_ui.pick_buttons["edit"].enabled = False
        self.sync_history()

    def _end_summary(self, state):
        f = self.frame
        self._detail_state = state
        self.end_label.visible = True
        if state != "Pending release":
            self.progress.text = ("Ready to commit. Enter or Commit." if self._can_commit() else
                                  "Select an affected pair below." if self.rows else
                                  "No change to commit." if self.reply.status == "CLEAR" else
                                  "Cannot commit. Adjust the target.")
        d = f["delta"]
        self.end_label.text = (
            f"End pose    {f['end_status']}    /    {state}    /    {len(f['affected'])} affected\n"
            f"From {f['delta_from_target_id'] or 'committed'}    +{len(d['added'])} new    "
            f"-{len(d['resolved'])} resolved    {len(d['changed'])} changed"
        )
        if self.mode == "Layout":
            self.end_label.text += f"\nWhole plant    {f['before_count']} -> {f['after_count']} policy violations"

    def _settle(self):
        if self.frame is None or not self.placing or self.inputs.busy or self.inputs.dirty:
            return
        tid = self.frame["target_id"]
        if not self.motion.is_current(tid):
            return
        try:
            sn, rows = self.motion.settle(tid)
        except (ValueError, RuntimeError) as exc:
            self.cancel()
            self.alert.text = f"REVIEW    /    {exc}"
            return
        if not self.motion.is_current(tid):
            return
        self._list_rows(rows, sn, f"End pose   /   {tid}")
        self._end_summary("Measured" if all(r["complete"] for r in rows) else "Review details")
        self.commit_button.enabled = self._can_commit()
        self.compare_ui.sync()

    def _can_commit(self):
        return bool(self.placing and self.frame and not self.inputs.busy and not self.compare_ui.side
                    and self.motion.layout == (self.mode == "Layout")
                    and not self.inputs.dirty and self.motion.can_commit_xyz(
                        self.inputs.coords.mm, self.frame["target_id"]))

    def go(self, mm):
        self.preview(mm)
        self._settle()

    def cancel(self):
        self.compare_ui.reset()
        self.measure_ui.stop_pick()
        self.overlay.cancel_drag()
        if args.selftest and self._editing:
            log("slider interrupted", self.inputs.keys.focused())
        self._slider_cancelled |= self._editing
        self._editing = False
        self._leave_detail(restore=True)
        self.motion.cancel()
        self.frame = None
        self._clear_results()
        self.inputs.cancel()
        self._show(None)
        self.alert.text = self.backend_error

    def commit(self):
        if not self._can_commit():
            self.commit_button.enabled = False
            return
        self._leave_detail(restore=True)
        self.compare_ui.reset()
        self.commit_button.enabled = False
        xyz = self.inputs.coords.mm
        reply = self.motion.commit_xyz(xyz, self.frame["target_id"])
        self.frame = None
        if reply.status == "ACCEPTED":
            self.accepted = reply
            self.replay_button.enabled = True
            self.view.refresh_placements(self.demo.scenario, self.demo.members())
            self._capture()
            if self.repair_tools.visible:
                self.return_list.text = f"Review list ({reply.violations})"
        self._clear_results()
        self._show(reply)
        log("commit", f"{xyz} mm:", ctl.describe(reply))

    def replay(self):
        if self.accepted is None:
            return
        self.cancel()
        xyz, revision = self.accepted.xyz_mm, self.accepted.based_on
        submit = self.demo.commit_layout_xyz if self.accepted.command == "layout commit" else self.demo.commit_xyz
        reply = submit(xyz, revision=revision, epoch=self.accepted.epoch)
        self._show(reply)
        log("replay", f"{xyz} mm at revision {revision}:", ctl.describe(reply))

    def end_pose_only(self):
        if not self.demo.scenario.subject or self.inputs.dirty or self.inputs.busy:
            return
        if not self.frame or not self.motion.is_current(self.frame["target_id"]):
            self.preview_target()
        self._settle()
        if not self.frame:
            return
        mm = self.inputs.rail_value()
        target = f"{mm:g}" if mm is not None else str(self.inputs.coords.mm)
        text = f"End pose alone at {target} mm: {self.frame['after_count']} violations in the whole plant."
        if self.rows:
            r = self.rows[0]
            text += f" First affected: {r['status']} #{r['a']} / #{r['b']}"
            if r["surface_gap_m"] is not None and r["required_m"] is not None:
                text += f", {r['surface_gap_m'] * 1000:.3f} mm of {r['required_m'] * 1000:.0f} mm"
        self.end_label.visible = True
        self.end_label.text = text
        log(text)

    def tighten_rule(self):
        if self.demo.scenario.name != "move" or not self.rule_button.enabled:
            return
        self.cancel()
        reply = self.demo.set_rule(fab.STRUCT, fab.PIPE, 40.)
        self.rule_button.enabled = reply.status != "UPDATED"
        self._capture()
        self._show(reply)
        log("rule", ctl.describe(reply))

    # ------------------------------------------------------------------ showing a reply
    def _show(self, reply):
        # A what-if belongs to a single target. Whole-plant results belong to a revision.
        self.end_label.text = ""
        self.end_label.visible = False
        self.overlay.clear()
        self.commit_button.enabled = self._can_commit()
        self.rev_badge.text = f"REV  {self.demo.revision}   "
        self.cancel_button.enabled = bool(reply) or self.inputs.dirty
        self.reply = reply
        demo = self.demo
        xyz = demo.committed_xyz_mm()
        offset = demo.rail_offset_mm(xyz)
        value = f"{offset:.3f}" if offset is not None else " / ".join(f"{v:.3f}" for v in xyz)
        self.revision_label.text = f"revision {demo.revision}   committed offset {value} mm"
        panel.motion_summary(self, reply)
        if not self.frame:
            self.refresh_view()
        if reply is None:
            self.numbers_label.text = self.pair_label.text = ""
            self.view.set_look("target", None)
            self.view.set_look("stop", None)
            return
        self.reason_label.text = ("Path    /    " if reply.command == "preview" else "") + ctl.REASONS[reply.reason]
        if reply.reason == "layout committed":
            self.reason_label.text = f"Design updated. {reply.violations} violations left. Path not checked."
        if reply.reason == "near limit":
            self.reason_label.text = "Clearance limit ahead. Shorten or redirect the move."
        if reply.limit and reply.status == "BLOCKED":
            self.reason_label.text += f"  #{reply.limit.a} / #{reply.limit.b}"
        if reply.status == "UPDATED":
            self.reason_label.text += " Preview again before committing."
        numbers = f"{reply.command}, checked against revision {reply.based_on}, {reply.ms:.3f} ms"
        if reply.offset_mm is not None:
            numbers = f"target {reply.offset_mm:.3f} mm. " + numbers
        elif reply.xyz_mm is not None:
            numbers = f"target XYZ {reply.xyz_mm} mm. " + numbers
        if reply.proven_mm is not None and reply.status == "BLOCKED":
            numbers += f". Proven clear for {reply.proven_mm:.3f} mm of path"
            if reply.stop_xyz_mm is not None:
                value = (f"{reply.stop_mm:.3f}" if reply.stop_mm is not None else
                         " / ".join(f"{v:.3f}" for v in reply.stop_xyz_mm))
                numbers += f", up to offset {value} mm"
        if reply.violations is not None:
            numbers += f". Violations in the plant now: {reply.violations}"
        self.numbers_label.text = numbers
        self._paint_reply(reply, xyz)

    def _paint_reply(self, reply, xyz):
        demo = self.demo
        limit = reply.limit
        if limit is None:
            self.pair_label.text = ""
        else:
            self.pair_label.text = (
                f"#{limit.a} {limit.name_a} / #{limit.b} {limit.name_b}: {limit.distance_mm:.3f} mm, "
                f"required {limit.required_mm:.3f} mm"
                + ("" if limit.violating else " (still outside the limit)")
            )
            # The sweep reports a witness along the path, even when the target is clear.
            where = "Start gap" if reply.reason == "start violation" else "Path gap"
            self.overlay.measure(
                limit.point_a,
                limit.point_b,
                f"{where} {limit.distance_mm:.3f} mm, required {limit.required_mm:.3f} mm",
                (0.9, 0.25, 0.25) if limit.violating else (1.0, 0.75, 0.1),
            )
        # The subject is drawn up to three times: committed (always), the requested target,
        # and, when the path was stopped short of it, the last pose that has a proof.
        if reply.xyz_mm is None or reply.status == "STALE":
            self.view.set_look("target", None)
            self.view.set_look("stop", None)
            return
        moved = np.linalg.norm(np.subtract(reply.xyz_mm, xyz)) > 1e-9
        self.view.set_poses("target", demo.targets_xyz(reply.xyz_mm))
        look = TARGET_LOOK.get(reply.status)
        if self.frame and self.frame["end_status"] == "CLEAR" and reply.status == "BLOCKED":
            look = "endpoint"
        self.view.set_look("target", look if moved else None)
        stopped = (
            reply.status == "BLOCKED"
            and reply.stop_xyz_mm is not None
            and (reply.proven_mm or 0.) > 0
        )
        if stopped:
            self.view.set_poses("stop", demo.targets_xyz(reply.stop_xyz_mm))
        self.view.set_look("stop", "stop" if stopped else None)

    # ------------------------------------------------------------------ scripted check
    def selftest(self, out):
        """Walk the operating manual (docs/展示操作手冊.md, section 4) step by step and check what the panel says.

        Exercise representative controls, the slider, the rail and the dock
        splitter with Kit input events. Also invoke callbacks directly for
        exact target values and verify the UI against the expected results.
        """
        os.makedirs(out, exist_ok=True)
        capture = omni.kit.renderer_capture.acquire_renderer_capture_interface()
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
            "omni.kit.ui_test", True
        )
        ui_test = importlib.import_module("omni.kit.ui_test")

        def frames(n):
            times = []
            for _ in range(n):
                t0 = time.perf_counter()
                kit.update()
                times.append((time.perf_counter() - t0) * 1000)
            return np.array(times)

        def shot(name):
            frames(20)
            capture.capture_next_frame_swapchain(os.path.join(out, name + ".png"))
            capture_viewport_to_file(
                self.viewport, os.path.join(out, name + "_viewport.png")
            )
            frames(8)
            log("shot", name)

        def expect(what, got, want):
            if got != want:
                raise AssertionError(f"{what}: got {got!r}, expected {want!r}")

        def shows(step, label, *parts):
            """The panel text of this step must contain every one of ``parts``."""
            for part in parts:
                if part not in label.text:
                    raise AssertionError(
                        f"manual {step}: the panel says {label.text!r}, expected to find {part!r}"
                    )
            log(f"manual {step}: ok")

        def on_screen(mm):
            ndc = self.viewport.world_to_ndc.Transform(
                Gf.Vec3d(*map(float, self.overlay.handle_position(mm / ctl.MM)))
            )
            frame = self.viewport_window.frame
            return ui_test.Vec2(
                frame.screen_position_x + (ndc[0] + 1) / 2 * frame.computed_width,
                frame.screen_position_y + (1 - ndc[1]) / 2 * frame.computed_height,
            )

        def drive(event):
            task = asyncio.ensure_future(event)
            while not task.done():
                kit.update()
            task.result()

        def drag(from_mm, to_mm):
            """Press the left button on the rail, move in 8 steps, release.  Returns where the slider ended up."""
            drive(
                ui_test.emulate_mouse_drag_and_drop(
                    on_screen(from_mm), on_screen(to_mm)
                )
            )
            frames(5)
            return self.slider.model.as_float

        def reset():  # the Reset scenario button
            self.open(self.demo.scenario.name)

        from omni.kit.ui_test.input import MouseEventType, emulate_mouse

        def click(widget):
            # New evidence, finder and paging controls can resize the scrolling
            # stack on successive Kit ticks. Wait for its screen rect to settle.
            frames(10)
            for _ in range(12):
                rect = (widget.screen_position_x, widget.screen_position_y, widget.computed_width, widget.computed_height)
                frames(2)
                if rect == (widget.screen_position_x, widget.screen_position_y, widget.computed_width, widget.computed_height):
                    break
            point = ui_test.Vec2(widget.screen_position_x + widget.computed_width / 2,
                                 widget.screen_position_y + widget.computed_height / 2)
            drive(emulate_mouse(MouseEventType.MOVE, point))
            frames(3)
            drive(emulate_mouse(MouseEventType.LEFT_BUTTON_DOWN))
            frames(2)
            drive(emulate_mouse(MouseEventType.LEFT_BUTTON_UP))
            frames(5)
            deadline = time.perf_counter() + 90
            while "CHECKING" in self.scans.states.values():
                if time.perf_counter() > deadline:
                    raise TimeoutError("Inspect check did not finish")
                frames(1)

        frames(60)
        from kit_plants import plant_checks
        plant_checks(self, out, expect, shows, shot, frames, click, drive)
        self.volumes.model.set_value(False)
        from kit_checks import repair_checks
        repair_checks(self, expect, shows, shot, frames, click, drive)
        from kit_move_checks import move_checks
        move_checks(self, expect, shows, shot, frames, click, drive)
        from kit_checks import workspace_checks, layout_checks
        workspace_checks(self, expect, shows, shot, frames, click)
        layout_checks(self, expect, shows, shot, frames, click)
        # Check a delivered frame, since writing a resize request can succeed
        # even when the renderer has stopped producing images.
        window = importlib.import_module("omni.appwindow").get_default_app_window()
        w, h = window.get_size()
        initial = self.check_viewport_fit()
        try:
            for dx in range(2, 242, 2):
                window.resize(w - dx, h - dx // 2)
                frames(2)
                if dx % 40 == 0:
                    frames(16)
                    log("resize probe", window.get_size(), self.check_viewport_fit())
            if self.check_viewport_fit() == initial:
                raise AssertionError("Viewport did not follow the window resize")
        finally:
            window.resize(w, h)
            frames(20)
        expect("restored viewport", self.check_viewport_fit(), initial)

        # Grab the actual splitter and pause longer than Kit's default 10-frame
        # mouse-pause timeout. Only releasing the button should resize the texture.
        panel = ui.Workspace.get_window("fabclash")
        pane = ui.Workspace.get_window("Viewport")
        dock_width = ui.Workspace.get_dock_id_width(panel.dock_id)
        x = (panel.position_x + panel.width + pane.position_x) / 2
        y = pane.position_y + pane.height / 2
        handle = self.viewport.frame_info["viewport_handle"]
        drive(emulate_mouse(MouseEventType.MOVE, ui_test.Vec2(x, y)))
        frames(5)
        drive(emulate_mouse(MouseEventType.LEFT_BUTTON_DOWN))
        try:
            frames(6)
            for dx in (20, 40, 60, 80):
                drive(emulate_mouse(MouseEventType.MOVE, ui_test.Vec2(x + dx, y)))
                frames(20)
                expect(
                    "same viewport while holding splitter",
                    self.viewport.frame_info["viewport_handle"],
                    handle,
                )
                expect(
                    "same texture while holding splitter",
                    self.viewport.resolution,
                    initial,
                )
        finally:
            drive(emulate_mouse(MouseEventType.LEFT_BUTTON_UP))
        frames(24)
        released = self.check_viewport_fit()
        if released[0] >= initial[0]:
            raise AssertionError("Splitter did not shrink the viewport")
        log(
            "splitter release",
            initial,
            "->",
            released,
            "handles",
            handle,
            "->",
            self.viewport.frame_info["viewport_handle"],
        )
        ui.Workspace.set_dock_id_width(panel.dock_id, dock_width)
        frames(24)
        expect("restored splitter", self.check_viewport_fit(), initial)
        log(
            f"{self.view.prototypes} prototypes; display error bound {self.view.display_error_mm:.4f} mm"
        )

        # ---- 4.1 the whole plant (scenario 3)
        self.open("clean")
        for button in (
            self.end_button,
            self.commit_button,
            self.replay_button,
            self.rule_button,
        ):
            expect("no movement controls on static plant", button.enabled, False)
        self.commit()
        self.end_pose_only()
        expect("empty commands ignored", self.demo.revision, 0)
        self.check_plant()
        shows(
            "4.1-1",
            self.plant_label,
            "25,483 objects, 19,902,056 triangles",
            "324,678,903 possible pairs",
            "23,794 of them reached the exact query",
            "0 reported pairs",
        )
        shows("clean verdict", self.scan_status, "CLEAR", "0 violations")
        self.look("Outside")
        shot("01_clean_outside")
        self.floor_controls.show(3)
        shot("02_clean_level4")
        t = frames(200)
        log(
            f"frame time, level 4 open: median {np.median(t):.1f} ms, p95 {np.percentile(t, 95):.1f} ms"
        )
        self.open("injected")
        self.check_plant()
        shows("4.1-3", self.plant_label, "12 reported pairs")
        shows("plant verdict", self.scan_status, "BLOCKED", "12 violations")
        expect("rows in the list", len(self.rows), 12)
        shot("03_injected_list")
        for step, k, status, name_a, name_b, gap in (
            ("4.1-4", 0, "hard", "slab", "riser", None),
            (
                "4.1-5",
                11,
                "clearance",
                "pump",
                "precision_3",
                "5100.000 mm, required 6000 mm",
            ),
            ("4.1-6", 7, "contained", "egress", "hanging", None),
        ):
            row = self.rows[k]
            expect(f"manual {step}: status of row {k + 1}", row["status"], status)
            if name_a not in row["name_a"] or name_b not in row["name_b"]:
                raise AssertionError(
                    f"manual {step}: row {k + 1} is {row['name_a']} / {row['name_b']}"
                )
            self.show_row(k)
            shows(step, self.pair_label, status)
            if gap:
                shows(step, self.pair_label, gap)
            shot(f"04_violation_{k}")
        self.look("Outside")
        expect("no selected pair in overview", self.pair_label.text, "")

        # ---- 4.2 CUDA
        comparison = self.compare_cuda()
        if comparison.available:
            shows(
                "4.2-1",
                self.plant_label,
                "the same 12 violations",
                "23,815 candidate pairs",
                "the GPU proved 9,459",
                "14,356 went back",
            )
        else:
            shows("4.2-1", self.plant_label, "CUDA unavailable")
        shot("05_cuda")

        # ---- 4.3 moving a machine (scenarios 1 and 2)
        self.open("move")
        shows("4.3-1", self.scenario_label, "16 of them move")
        frames(25)
        slider = self.slider
        def slider_point(fraction):
            return ui_test.Vec2(slider.screen_position_x + fraction * slider.computed_width,
                                slider.screen_position_y + slider.computed_height / 2)

        for start, end, clear in ((.07, .23, False), (.23, .09, True)):
            drive(ui_test.emulate_mouse_drag_and_drop(slider_point(start), slider_point(end)))
            frames(5)
            log("slider release", slider.model.as_float, self.end_label.text, self.inputs.busy, self.inputs.dirty,
                self.alert.text, self.inputs.keys.focused())
            expect("slider settled", self._rows_snapshot is not None, True)
            expect("permission after slider release", self.commit_button.enabled, clear)
            expect("slider preview only", self.demo.revision, 0)
        self.cancel()
        self.go(1000.0)
        expect("manual 4.3-2: status", self.status_label.text, "BLOCKED")
        shows("4.3-2", self.numbers_label, "Proven clear for 184.995 mm")
        limit = self.reply.limit
        lines = self.demo.scenario.subject[2:]
        if (
            not limit
            or limit.name_a != "slab"
            or limit.b not in lines
            or limit.name_b != "hookup"
        ):
            raise AssertionError("expected a slab and one of the moving lines")
        shows(
            "4.3-2",
            self.pair_label,
            f"#{limit.a} slab / #{limit.b} hookup: 25.005 mm, required 25.000 mm (still outside the limit)",
        )
        click(self.end_button)
        shows("4.3-3", self.end_label, "End pose alone at 1000 mm: 0 violations")
        shot("06_move_1000_blocked")
        self.look("Machine from above")
        shot("07_move_1000_above")
        self.look("Under the slab")
        for mm, status, count, worst in (
            (180, "CLEAR", 0, ""),
            (190, "BLOCKED", 14, "clearance"),
            (210, "BLOCKED", 14, "contact"),
            (215, "BLOCKED", 14, "hard"),
        ):
            self.go(float(mm))
            expect(f"manual 4.3-5: status at {mm}", self.status_label.text, status)
            if status == "BLOCKED":
                shows(f"4.3-5 at {mm}", self.numbers_label, "up to offset 184.995 mm")
            self.end_pose_only()
            shows(
                f"4.3-5 at {mm}",
                self.end_label,
                f"End pose alone at {mm} mm: {count} violations",
                worst,
            )
            if mm == 190:
                shows("4.3-5 at 190", self.end_label, "20.000 mm of 25 mm")
            if mm != 210:
                shot(f"08_move_{mm}")
        # step 6: the mouse on the rail, in the drag view
        self.drag_view()
        frames(30)
        pixel = 1000 / abs(
            on_screen(1000).x - on_screen(0).x
        )  # millimetres of travel per pixel
        got = drag(self.slider.model.as_float, 150)
        log(
            f"mouse drag in the drag view, to 150 mm: slider at {got:.1f} mm, {self.status_label.text}; one pixel is {pixel:.1f} mm"
        )
        if abs(got - 150) > 1.5 * pixel + 1:
            raise AssertionError(
                "the drag in the drag view did not arrive where the mouse was released"
            )
        expect("manual 4.3-6: dragged to 150", self.status_label.text, "CLEAR")
        expect("clear rail released", self.commit_button.enabled, True)
        shot("17_drag_view_150")
        got = drag(got, 230)
        log(
            f"mouse drag in the drag view, to 230 mm: slider at {got:.1f} mm, {ctl.describe(self.reply)}"
        )
        expect("manual 4.3-6: dragged to 230", self.status_label.text, "BLOCKED")
        expect("blocked rail released", (self.commit_button.enabled, self._rows_snapshot is not None),
               (False, True))
        shows("4.3-6", self.numbers_label, "up to offset 184.995 mm")
        shot("18_drag_view_230")
        got = drag(got, 120)
        expect("manual 4.3-6: dragged back to 120", self.status_label.text, "CLEAR")
        expect("manual 4.3-6: a drag commits nothing", self.demo.revision, 0)
        t = []
        for k in range(200):
            t0 = time.perf_counter()
            self.slider.model.set_value(float(k * 5))
            t1 = time.perf_counter()
            kit.update()
            t2 = time.perf_counter()
            t.append((t1 - t0, t2 - t1, t2 - t0))
        for name, sample in zip(
            ("slider callback", "kit.update", "slider + update"), np.array(t).T * 1000
        ):
            p50, p95, p99 = np.percentile(sample, [50, 95, 99])
            log(
                f"{name} (200 steps): median {p50:.2f} ms, p95 {p95:.2f} ms, p99 {p99:.2f} ms"
            )
        self.look("Under the slab")
        self.go(50.0)
        shows("fresh endpoint", self.end_label, "End pose    CLEAR")
        self.commit()
        expect("manual 4.3-7: status", self.status_label.text, "ACCEPTED")
        shows("4.3-7", self.revision_label, "revision 1", "committed offset 50.000 mm")
        shot("09_commit_50")
        self.replay()
        expect("manual 4.3-8: status", self.status_label.text, "STALE")
        shows("4.3-8", self.revision_label, "revision 1", "committed offset 50.000 mm")
        shot("10_replay_stale")
        self.check_plant()  # from scratch, on the reference copy; raises if it disagrees with the editor
        shows("4.3-9", self.plant_label, "25,483 objects", "0 reported pairs")
        shows("4.3-9 verdict", self.scan_status, "CLEAR", "0 violations")

        # ---- 4.4 a rule change (scenario 2)
        reset()
        self.go(180.0)
        self.end_pose_only()
        shows("before rule", self.end_label, "0 violations")
        self.check_plant()
        expect("manual 4.4-1: status", self.status_label.text, "CLEAR")
        shows("4.4-1", self.revision_label, "revision 0")
        self.tighten_rule()
        expect("old what-if cleared", self.end_label.text, "")
        expect("old check cleared", self.plant_label.text, "")
        expect("old preview invalidated", self.commit_button.enabled, False)
        self.commit()
        expect("manual 4.4-2: status", self.status_label.text, "UPDATED")
        shows("4.4-2", self.revision_label, "revision 1")
        shows("4.4-2", self.numbers_label, "Violations in the plant now: 0")
        self.go(180.0)
        expect("manual 4.4-3: status", self.status_label.text, "BLOCKED")
        shows("4.4-3", self.numbers_label, "Proven clear for 169.995 mm")
        shows("4.4-3", self.pair_label, "40.005 mm, required 40.000 mm")
        shot("11_rule_40mm")
        self.end_pose_only()
        shows("after rule", self.end_label, "14 violations")

        reset()
        self.go(180.0)
        self.commit()
        self.check_plant()
        self.tighten_rule()
        shows("new violations", self.numbers_label, "Violations in the plant now: 14")
        expect("old list cleared", self.plant_label.text, "")
        self.check_plant()
        expect("updated list", len(self.rows), 14)
        self.show_row(0)
        self.look("Under the slab")
        expect("keep the current check on camera change", len(self.rows), 14)
        expect("selection cleared", self.pair_label.text, "")
        reset()
        expect("reset list", self.rows, [])
        self.go(170.0)
        self.commit()
        self.tighten_rule()
        self.go(0.0)
        expect("sampled return", self.status_label.text, "REVIEW")
        expect("no false proof", "Proven clear" in self.numbers_label.text, False)
        expect("no orange stop", self.reply.stop_mm, None)

        # ---- 4.5 the precision instrument (scenario 2)
        self.open("instrument")
        self.go(900.0)
        self.end_pose_only()
        expect("manual 4.5-2: status", self.status_label.text, "BLOCKED")
        shows("4.5-2", self.numbers_label, "Proven clear for 199.995 mm")
        shows("4.5-2", self.pair_label, "1000.005 mm, required 1000.000 mm")
        shows(
            "4.5-2",
            self.end_label,
            "End pose alone at 900 mm: 1 violations",
            "clearance",
            "300.000 mm of 1000 mm",
        )
        shot("12_instrument")
        self.go(199.0)
        expect("manual 4.5-3: status", self.status_label.text, "CLEAR")

        # ---- 4.6 a move the engine cannot certify
        self.open("review")
        self.go(0.4)
        expect("manual 4.6-2: status", self.status_label.text, "CLEAR")
        self.go(0.5)
        expect("sampled boundary", self.status_label.text, "REVIEW")
        expect("no proof for samples", "Proven clear" in self.numbers_label.text, False)
        self.go(200.0)
        self.commit()
        expect("manual 4.6-3: status", self.status_label.text, "REVIEW")
        shows("4.6-3", self.revision_label, "revision 0")
        shot("13_review")

        # ---- beyond the manual: the rail in the other views and the other scenarios
        self.open("move")
        self.look("Machine from above")
        frames(30)
        got = drag(0, 600)
        log(
            f"mouse drag on the rail, 0 -> 600 mm: slider at {got:.1f} mm, {ctl.describe(self.reply)}"
        )
        if abs(got - 600) > 20:
            raise AssertionError("the drag did not arrive where the mouse was released")
        expect(
            "after dragging to 600",
            (self.reply.status, round(self.reply.stop_mm, 3)),
            ("BLOCKED", 184.995),
        )
        shot("14_drag_600")
        got = drag(got, 100)
        log(
            f"mouse drag on the rail, back to 100 mm: slider at {got:.1f} mm, {ctl.describe(self.reply)}"
        )
        if abs(got - 100) > 20:
            raise AssertionError(
                "the drag back did not arrive where the mouse was released"
            )
        expect("after dragging back to 100", self.reply.status, "CLEAR")
        shot("15_drag_100")
        self.look("Under the slab")
        frames(30)
        got = drag(got, 400)
        log(
            f"mouse drag from under the slab, to 400 mm: slider at {got:.1f} mm, {self.reply.status}"
        )
        if abs(got - 400) > 20:
            raise AssertionError(
                "the drag in the second view did not arrive where the mouse was released"
            )
        shot("16_drag_under_slab")
        for name in ("instrument", "review"):
            self.open(name)
            self.drag_view()
            frames(30)
            aim = 0.5 * self.slider.max
            pixel = 1000 / abs(on_screen(1000).x - on_screen(0).x)
            got = drag(0, aim)
            log(
                f"{name}: mouse drag in the drag view, to {aim:.0f} mm: slider at {got:.1f} mm, {self.reply.status}; "
                f"one pixel is {pixel:.1f} mm"
            )
            if abs(got - aim) > 1.5 * pixel + 1:
                raise AssertionError(
                    f"{name}: the drag did not arrive where the mouse was released"
                )
            shot(f"19_drag_view_{name}")
        # Kit writes screenshots asynchronously. Keep pumping frames until the
        # final PNG is complete. The parent still decodes every file on exit.
        from check_gui import SHOTS

        deadline = time.monotonic() + 15
        for name in SHOTS:
            for suffix in (".png", "_viewport.png"):
                path = os.path.join(out, name + suffix)
                while True:
                    try:
                        with open(path, "rb") as png:
                            png.seek(-8, os.SEEK_END)
                            if png.read(4) == b"IEND":
                                break
                    except OSError:
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Incomplete screenshot: {path}")
                    kit.update()
        log("SELFTEST STEPS OK")

    def check_viewport_fit(self):
        """Validate the latest rendered frame after the layout has settled (tests only)."""
        frame = self.viewport_window.frame
        dpi = ui.Workspace.get_dpi_scale()
        scale = args.render_scale
        # Kit truncates logical dimensions before applying DPI, then applies render scale.
        logical = int(frame.computed_width), int(frame.computed_height)
        pixels = tuple(int(d * dpi) for d in logical)
        expected = tuple(int(d * scale) for d in pixels)
        rendered = self.viewport.frame_info.get("resolution")
        if (
            min(expected) <= 1
            or rendered != expected
            or self.viewport.resolution != expected
        ):
            raise AssertionError(
                f"viewport {expected}, requested {self.viewport.resolution}, rendered {rendered}"
            )
        return rendered


def create_app():
    # Render one primitive first. An empty stage doesn't trigger every part
    # of the renderer's lazy initialization. Never add it to a collision scene.
    stage = omni.usd.get_context().get_stage()
    warm = UsdGeom.Cube.Define(stage, "/FabclashStartup")
    warm.CreateSizeAttr(0.001)
    try:
        for _ in range(20):
            kit.update()
    finally:
        stage.RemovePrim(warm.GetPath())
    log("initial viewport ready")
    app = App()
    for _ in range(10):
        kit.update()
    app.dock()
    for _ in range(10):
        kit.update()
    widget = app.viewport_window.viewport_widget
    widget.expand_viewport = False
    widget.resolution_uses_dpi = True
    app.viewport.resolution_scale = args.render_scale
    widget.fill_frame = True
    if not app.placing:
        app.show_outside()
    log("fit viewport", app.viewport.resolution, "render scale", args.render_scale)
    return app


def main():
    app = create_app()
    try:
        if args.check_panel:
            from kit_panel import check_panel
            check_panel(app, kit.update, args.check_panel, args.test_dpi)
            log("PANEL CHECKS OK")
            return
        if args.check_workflow:
            from kit_workflow import check_workflow
            check_workflow(app, kit.update)
            log("WORKFLOW CHECKS OK")
            return
        if args.selftest:
            try:
                app.selftest(os.path.abspath(args.selftest))
            except Exception:
                import traceback

                traceback.print_exc()
                log("SELFTEST FAILED")
            return
        log("ready")
        while kit.is_running():
            app.batch.step()
            kit.update()
    finally:
        app._panel_update = None
        app.scans.close()
        app.inputs.keys.close()
        app.measure_ui.picker.close()
        app.view.clear_background()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # kit.close() ends the process at once, so the traceback has to be printed first.
        import traceback

        traceback.print_exc()
        log("FAILED")
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        kit.close()
