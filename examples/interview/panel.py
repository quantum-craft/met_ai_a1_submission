"""Three task views. The result card and the 3D marker use the same selection."""
from contextlib import contextmanager

import omni.ui as ui

import presentation as p
from inspect_results import NO_CANDIDATES_LABEL, SORTS, confirmed_count, empty_reason, status as scan_state
from plant_tools import PlantTools, guarded_field
from floor_controls import FloorControls
from measure_ui import MeasureUI
from batch_measure import Batch
from compare_ui import Comparison
from coordinates import STEPS_UM

ACTIVE = 0xFF875F18
IDLE = 0xFF493E36
DARK = 0xFF2E251E
COLOUR = {"BLOCKED": p.RED, "CLEAR": p.GREEN, "ACCEPTED": p.GREEN, "REVIEW": p.GOLD,
          "STALE": p.GOLD, "UPDATED": p.CYAN, "PENDING": p.GOLD, "NO_CANDIDATES": p.WHITE}


def button(text, action, **kwargs):
    return ui.Button(text, clicked_fn=action, **kwargs)


def caption(text="", color=p.WHITE, size=14):
    return ui.Label(text, height=0, word_wrap=True, style={"color": color, "font_size": size})


def headline(size=22, color=p.WHITE):
    # Large dynamic labels must stay on a single line in Kit, including their unit.
    return ui.Label("", height=size+7, word_wrap=False, style={"font_size": size, "color": color})


def strip(height=26):
    return ui.HStack(height=height, spacing=4)


def highlight(widget, selected):
    widget.style = {"background_color": ACTIVE if selected else IDLE}


@contextmanager
def card():
    with ui.ZStack(height=0):
        ui.Rectangle(style={"background_color": DARK, "border_radius": 6})
        with ui.HStack(height=0):
            ui.Spacer(width=10)
            with ui.VStack(height=0, spacing=3):
                ui.Spacer(height=5)
                yield
                ui.Spacer(height=5)
            ui.Spacer(width=10)


def placement(app):
    inputs = app.inputs
    with strip(29):
        for mode in ("Move", "Layout"):
            app.tabs[mode] = button(mode, lambda x=mode: app.switch_mode(x))
    app.tabs["Move"].tooltip = "Transport: check path and destination"
    app.tabs["Layout"].tooltip = "Design only: check destination. No transport or load-bearing proof."
    with strip():
        app.rail_button = button("Rail", inputs.use_rail)
        app.xyz_button = button("XYZ  (W)", inputs.select)
        app.frame_button = button("Focus  (F)", inputs.focus)
    app.repair_tools = strip(29)
    with app.repair_tools:
        app.return_list = button("Review list", lambda: app.switch_mode("Inspect", background=True))
        app.return_list.tooltip = "Discard any uncommitted preview and recheck the whole plant"
    app.offset_label = caption(color=p.CYAN, size=13)
    app.slider = ui.FloatSlider(min=0., max=1000., height=24, format="%.3f")
    app.slider.model.add_value_changed_fn(app._slider_moved)
    app.slider.model.add_begin_edit_fn(app._slider_began)
    app.slider.model.add_end_edit_fn(app._slider_ended)
    app.off_rail_label = caption("Off rail. Use XYZ or choose a new rail preset.", p.GOLD, 13)
    app.preset_buttons = strip()


def input_tools(app):
    inputs = app.inputs
    app.examples = ui.CollapsableFrame("Examples & rules", collapsed=True, height=0)
    with app.examples:
        with ui.VStack(height=0, spacing=4):
            caption("Opening an example resets the scene.", p.GOLD, 13)
            for pair in ((("move", "Machine + 15"), ("injected", "Example layout")),
                         (("instrument", "Foreign pipe"), ("review", "No proof"))):
                with strip():
                    for name, title in pair:
                        button(title, lambda n=name: app.open_subject(n))
            with strip():
                app.rule_button = button("Pipe rule 40 mm", app.tighten_rule)
                app.replay_button = button("Replay commit", app.replay)
            with strip():
                button("Reset scenario", app.reset_scenario)
    app.fields = []
    with strip():
        for axis, colour in zip("XYZ", (p.RED, p.GREEN, p.CYAN)):
            ui.Label(axis, width=13, style={"color": colour})
            field = ui.StringField()
            field.model.add_begin_edit_fn(inputs.begin_field)
            field.model.add_value_changed_fn(inputs.edited)
            field.model.add_end_edit_fn(inputs.end_field)
            field.tooltip = "Millimetres or um. Enter previews only. Esc discards the draft."
            app.fields.append(field)
    with strip():
        app.coord_button = button("Offset (mm)", inputs.switch_units)
        app.coord_button.tooltip = "Switch between world position and offset from the initial pose"
        app.apply_button = button("Apply preview", inputs.keys.request_preview)
    app.coord_note = caption(color=p.MUTED, size=13)
    app.key_label = caption(color=p.CYAN, size=13)
    app.key_tools = ui.CollapsableFrame("Step & axis lock", collapsed=True, height=0)
    with app.key_tools:
        with ui.VStack(height=0, spacing=3):
            caption("Step in mm   /   Shift multiplies by 10", p.MUTED, 13)
            app.step_buttons = {}
            for steps in (STEPS_UM[:4], STEPS_UM[4:]):
                with strip():
                    for um in steps:
                        app.step_buttons[um] = button(f"{um / 1000:g}", lambda v=um: inputs.set_step(v))
            with strip():
                app.lock_buttons = {axis: button(f"Lock {axis}", lambda a=axis: inputs.lock(a)) for axis in "XYZ"}


def measure(app):
    app.measure_labels, app.choose = {}, {}
    for side, tint in (("a", p.CYAN), ("b", p.GOLD)):
        with ui.HStack(height=0, spacing=5):
            app.choose[side] = button("Find object " + side.upper(), lambda k=side: app.choose_side(k),
                                      width=112, height=26)
            app.measure_labels[side] = caption(color=tint, size=13)
            app.measure_ui.pick_button(side)
    with strip(28):
        app.measure_now = button("Measure pair", app.measure_ids)
        app.swap_button = button("Swap", app.swap_pair, width=70)
        app.reset_button = button("Reset pair", app.reset_pair, width=92)
    app.measure_hint = caption(color=p.CYAN, size=13)
    app.advanced_ids = ui.CollapsableFrame("Advanced / local IDs", collapsed=True, height=0)
    with app.advanced_ids:
        with ui.VStack(height=0, spacing=3):
            caption("Local to this plant. -1 means unselected.", p.MUTED, 13)
            with strip(29):
                ui.Label("A", width=12)
                app.id_a = guarded_field(app, ui.IntField())
                ui.Label("B", width=12)
                app.id_b = guarded_field(app, ui.IntField())
    app.column_example = ui.CollapsableFrame("Example only   /   25 mm column", collapsed=True, height=0)
    app.column_buttons = {}
    with app.column_example:
        with ui.VStack(height=0, spacing=4):
            with strip(29):
                for gap in (24999, 25000, 25001):
                    app.column_buttons[gap] = button(f"{gap/1000:.3f} mm", lambda n=gap: app.measure_column(n))
            with strip():
                ui.Label("Gap (um)", width=71)
                app.gap_field = guarded_field(app, ui.IntField())
                button("Measure gap", lambda: app.measure_column(app.gap_field.model.as_int))
    for widget in (app.id_a, app.id_b):
        widget.model.add_value_changed_fn(app.measure_draft)


def detail(app):
    app.detail_card = ui.VStack(height=0)
    with app.detail_card, card():
        app.verdict = headline()
        app.objects = caption(size=16)
        ui.Line(height=2, style={"color": IDLE})
        app.metric_heading = headline(13, p.CYAN)
        app.metric = headline(28)
        app.secondary = caption(size=16)
        app.region_bar = strip(28)
        with app.region_bar:
            app.previous_button = button("Previous region", lambda: app.next_region(-1))
            app.region_button = button("Next region", app.next_region)
        ui.Spacer(height=3)
        app.location_heading = headline(13, p.CYAN)
        app.point_table = ui.VStack(height=0, spacing=2)
        app.locations = []
        with app.point_table:
            app.point_keys = strip(17)
            with app.point_keys:
                ui.Spacer(width=22)
                ui.Label("A    /    Blue", style={"font_size": 13, "color": p.CYAN})
                ui.Label("B    /    Yellow", style={"font_size": 13, "color": p.GOLD})
            for axis, colour in zip("XYZ", (p.RED, p.GREEN, p.CYAN)):
                with strip(20):
                    ui.Label(axis, width=22, style={"font_size": 15, "color": colour})
                    app.locations.append((ui.Label("", style={"font_size": 15}),
                                          ui.Label("", style={"font_size": 15})))
    # A wrapped warning must reserve space before the next row of buttons.
    app.note = caption(color=p.GOLD)
    app.actions = ui.VStack(height=0, spacing=3)
    with app.actions:
        with strip(30):
            app.edit_a = button("Edit A", lambda: app.repair_side(0))
            app.fix_button = button("Edit B", lambda: app.repair_side(1))
        app.repair_note = caption(color=p.CYAN, size=13)
    app.overlap_bar = strip()
    with app.overlap_bar:
        app.only_button = button("Overlap only", app.intersection_only)
        app.show_button = button("Hide overlap", app.toggle_intersection)
    app.legend_label = caption(color=p.MUTED, size=13)
    app.compare_bar = strip(29)
    with app.compare_bar:
        app.compare_button = button("Example comparison", app.compare_layout)
        app.compare_button.tooltip = "Read-only comparison with the design placement"


def reflow(app):
    # Kit may keep the last content width when only the splitter moves.
    # Measure the outer dock, not the potentially stale child rectangle.
    w = app.window
    width = ui.Workspace.get_dock_id_width(w.dock_id) if w.docked else w.width
    if not w.visible or width <= 0:
        return
    # A previously hidden row (e.g. Show overlap after Undo) can bring
    # its old minimum width back even if the dock size has not changed.
    # Switching between contact, overlap and a gap changes the number
    # of rows. Kit may reuse the shorter card until the next resize.
    clipped_table = False
    if app.detail_card.visible and app.point_table.visible:
        z = app.locations[-1][0]
        clipped_table = (z.screen_position_y + z.computed_height >
                         app.detail_card.screen_position_y + app.detail_card.computed_height + 1)
    if not clipped_table and app.form.computed_width <= width and app.canvas.computed_width <= width:
        app.stale_size = None
        return
    size = (width, app.form.computed_width, app.canvas.computed_width, clipped_table)
    if size != app.stale_size:
        app.stale_size = size
        w.frame.set_style(app.panel_style)
        w.frame.invalidate_raster()


def build(app):
    w = app.window = ui.Window("fabclash", width=540, height=930)
    app.stale_size = None
    app.panel_style = {
        "Button": {"background_color": IDLE, "border_radius": 4},
        "Button:hovered": {"background_color": 0xFF745E4B},
        "Button:pressed": {"background_color": ACTIVE},
        "Button.Label": {"color": p.WHITE, "font_size": 14},
        "Button:disabled": {"background_color": 0xFF332E2C},
        "Button.Label:disabled": {"color": 0xFF998B80},
        "Field": {"background_color": DARK, "color": p.WHITE},
        "CollapsableFrame": {"background_color": 0xFF38312B, "secondary_color": DARK},
        "CollapsableFrame.Title": {"font_size": 14, "color": p.WHITE},
    }
    w.frame.set_style(app.panel_style)
    with w.frame:
        app.form = ui.VStack(spacing=5)
        with app.form:
            with ui.HStack(height=24):
                app.heading = ui.Label("", elided_text=True, style={"font_size": 14, "color": p.CYAN})
                app.undo_button = button("Undo", lambda: app.history_step("undo"), width=55, visible=False)
                app.redo_button = button("Redo", lambda: app.history_step("redo"), width=55, visible=False)
                app.rev_badge = ui.Label("", width=0, style={"color": p.MUTED})
            app.tabs = {}
            with strip(34):
                app.tabs["Edit"] = button("1  Edit", app.enter_edit)
                app.tabs["Measure"] = button("2  Measure", lambda: app.switch_mode("Measure"))
                app.tabs["Inspect"] = button("3  Inspect", lambda: app.switch_mode("Inspect", background=True))
            app.scenario_label = caption(size=13)
            app.import_notice = caption(color=p.GOLD, size=13)
            app.view_status = caption(color=p.CYAN, size=13)
            app.return_view = button("Return view", app.return_from_locator, visible=False, height=25)
            app.alert = caption(color=p.GOLD)
            # The splitter can leave the scrolling child without mouse focus.
            # Keep the rail in the parent so its first drag reaches the slider.
            app.move_bar = ui.VStack(height=0, spacing=4)
            with app.move_bar:
                placement(app)
            app.scroll = ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF)
            with app.scroll:
                app.canvas = ui.VStack(height=0, spacing=6)
                with app.canvas:
                    app.inspect_bar = ui.VStack(height=0, spacing=4)
                    with app.inspect_bar:
                        app.sample_bar = strip()
                        with app.sample_bar:
                            button("As designed", lambda: app.open_scan("clean", background=True)).tooltip = "Reload clean example"
                            app.inject_button = button("11 design errors", lambda: app.open_scan("injected", background=True))
                            app.inject_button.tooltip = "Reload injected example. Discards current edits."
                        with strip(44):
                            app.scan_all = button("Check whole plant", lambda: app.check_plant(background=True))
                            app.scan_building = button("Equipment x building", lambda: app.check_plant(
                                "equipment_structure", background=True))
                    app.measure_ui = MeasureUI(app)
                    app.measure_ui.edit_pick_button()
                    app.measure_bar = ui.VStack(height=0, spacing=4)
                    with app.measure_bar:
                        measure(app)
                    app.measure_ui.pick_controls()
                    app.detail_box = strip()
                    with app.detail_box:
                        app.back_button = button("Back", app.back)
                        app.focus_button = button("Focus  (F)", app.focus)
                        app.view_caption = caption("Background", color=p.MUTED, size=13)
                    app.measure_ui.build_display(app.detail_box)
                    app.pair_bar = strip(29)
                    with app.pair_bar:
                        app.prev_pair = button("Previous pair", lambda: None)
                        app.pair_index = ui.Label("", alignment=ui.Alignment.CENTER, style={"color": p.CYAN})
                        app.next_pair = button("Next pair", lambda: None)
                    app.fit_pair = button("Fit whole pair", app.fit_pair_view, height=25, visible=False)
                    app.focus_note = caption(color=p.GOLD, size=13)
                    app.focus_note.visible = False
                    app.input_tools = ui.VStack(height=0, spacing=4)
                    with app.input_tools:
                        input_tools(app)
                    app.batch = Batch(app)
                    app.pick_samples = strip()
                    with app.pick_samples:
                        button("Example: Machine + 15", lambda: app.open("move", placement="Move"))
                    app.tools = PlantTools(app)
                    app.motion_summary = ui.VStack(height=0, spacing=4)
                    with app.motion_summary:
                        app.motion_card = ui.VStack(height=0)
                        with app.motion_card, card():
                            app.status_label = headline()
                            app.reason_label = caption()
                            app.path_label = caption(color=p.CYAN, size=15)
                            app.end_status = caption(size=15)
                            app.progress = caption(color=p.MUTED, size=13)
                        with strip(30):
                            app.commit_button = button("Commit", app.commit)
                            app.cancel_button = button("Cancel", app.cancel)
                    app.compare_ui = Comparison(app)
                    app.scan_result = ui.VStack(height=0)
                    with app.scan_result:
                        with card():
                            app.scan_status = headline(20)
                            app.scan_scope = caption()
                            app.scan_stats = caption(color=p.CYAN)
                            app.scan_time = caption(color=p.WHITE, size=13)
                            app.scan_note = caption(color=p.GOLD, size=13)
                            app.bounds_button = button("", app.show_bounds, height=26, visible=False)
                            app.bounds_button.tooltip = "Show the affected pairs and open a row for the reason."
                    app.layout_label = caption(color=p.CYAN)
                    app.trial_bar = strip(29)
                    with app.trial_bar:
                        app.original_button = button("Original", app.original)
                        app.restore_button = button("Commit restore", app.commit_restore)
                    detail(app)
                    app.list_box = ui.VStack(height=0, spacing=4)
                    with app.list_box:
                        app.rows_title = caption(color=p.CYAN, size=13)
                        app.filters = ui.CollapsableFrame("Filter results", collapsed=True, height=0)
                        app.filter_buttons = {}
                        with app.filters:
                            with ui.VStack(height=0, spacing=3):
                                for categories in (p.FILTERS[:3], p.FILTERS[3:]):
                                    with strip(24):
                                        for category in categories:
                                            app.filter_buttons[category] = button(category, lambda c=category: app.filter_rows(c))
                                with strip(25):
                                    ui.Label("Sort by", width=68)
                                    app.sort_menu = ui.ComboBox(0, *SORTS)
                                    app.sort_order = app.sort_menu.model.get_item_value_model()
                                    app.sort_order.add_value_changed_fn(app.sort_results)
                        app.result_search = strip()
                        with app.result_search:
                            app.result_query = guarded_field(app, ui.StringField())
                            app.result_query.tooltip = "Filter by source ID, role or #number"
                            button("Find", app.find_results, width=56)
                            button("Reset", app.reset_filter, width=58)
                        app.pager = strip()
                        with app.pager:
                            app.prev_page = button("Prev", lambda: app.go_page(app.page_no - 1))
                            app.page_field = guarded_field(app, ui.IntField())
                            app.go_button = button("Go", lambda: app.go_page(app.page_field.model.as_int))
                            app.next_page = button("Next", lambda: app.go_page(app.page_no + 1))
                        app.rows_frame = ui.ScrollingFrame(height=200,
                            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF)
                    app.end_tools = ui.VStack(height=0, spacing=4)
                    with app.end_tools:
                        app.end_button = button("End pose only", app.end_pose_only, height=26)
                        app.end_label = caption(color=p.CYAN, size=13)
                    app.cuda_button = button("CPU / CUDA", app.compare_cuda, height=26)
                    app.cameras = ui.CollapsableFrame("Cameras & visibility", collapsed=True, height=0)
                    with app.cameras:
                        with ui.VStack(height=0, spacing=4):
                            app.floor_controls = FloorControls(app)
                            app.view_buttons = strip()
                            with ui.HStack(height=22, spacing=6):
                                app.volumes = ui.CheckBox(width=20)
                                ui.Label("Show work areas and keep-out volumes", style={"font_size": 13})
                    def volume_change(m):
                        app.view.show_volumes(m.as_bool)
                        app.paint_picks()
                    app.volumes.model.add_value_changed_fn(volume_change)
                    ui.Spacer(height=8)
            # Reserve a separate slot. Changes in measured content or visibility
            # inside the scrolling canvas can never move the footer onto a button.
            app.technical = ui.CollapsableFrame("Technical details", collapsed=True, height=0)
            with app.technical:
                with ui.ScrollingFrame(height=150, horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                    with ui.VStack(height=0, spacing=5):
                        app.plant_label = caption()
                        app.numbers_label = caption()
                        app.pair_label = caption()
                        app.revision_label = caption(color=p.MUTED, size=13)
                        app.picture_label = caption(color=p.MUTED, size=13)


def mode(app, name):
    app.mode = name
    task = "Edit" if app.placing or name == "Pick" else name
    app.heading.text = {"Edit": "01    Live editing", "Measure": "02    Precision clearance",
                        "Inspect": "03    Plant inspection"}[task]
    app.tabs["Edit"].tooltip = "Open the move and layout tools"
    app.repair_tools.visible = name == "Layout"
    app.return_list.text = "Review list"
    app.examples.visible = not app.demo.scenario.external
    app.sample_bar.visible = not app.demo.scenario.external
    app.column_example.visible = not app.demo.scenario.external
    app.inject_button.text = ("Reload errors" if app.demo.scenario.name == "injected"
                              and app.demo.revision else "11 design errors")
    app.commit_button.text = "Commit layout" if name == "Layout" else "Commit"
    app.commit_button.tooltip = ("Update design only. No transport path is checked."
                                 if name == "Layout" else "Recheck path and endpoint before moving")
    app.end_button.text = "Check target" if name == "Layout" else "End pose only"
    for tab, widget in app.tabs.items():
        highlight(widget, tab in (task, name))
    layout(app)


def layout(app):
    """Keep only task-relevant actions visible, including a way out of a trial."""
    detail, scan = app._detail, app.mode == "Inspect"
    edit = app.placing and not detail
    app.inspect_bar.visible = app.cuda_button.visible = scan and not detail
    app.move_bar.visible = app.input_tools.visible = app.motion_summary.visible = edit
    app.motion_card.visible = app.end_tools.visible = edit and not app.inputs.dirty
    app.measure_bar.visible = app.mode == "Measure"
    app.tools.file.visible = scan and not detail and not app._comparison
    app.pick_samples.visible = app.mode == "Pick" and not app.demo.scenario.external
    app.tools.finder.visible = not detail and not app._comparison and not app._column
    if app.mode == "Pick":
        app.tools.finder.collapsed = False
    app.cameras.visible = not detail and not app._column
    app.list_box.visible = bool(app.rows) and not detail and app.mode != "Measure" and not app.inputs.dirty
    app.scan_result.visible = scan and not detail
    app.layout_label.visible = app.trial_bar.visible = app._comparison is not None
    restoring = bool(app._comparison and "pipe" in app._comparison)
    app.restore_button.visible = restoring
    app.original_button.text = "Cancel restore" if restoring else "Original"
    app.detail_box.visible = app.detail_card.visible = app.legend_label.visible = detail
    app.note.visible = detail and bool(app.note.text)
    if not detail:
        app.pair_bar.visible = app.fit_pair.visible = app.focus_note.visible = False
        app.actions.visible = app.compare_bar.visible = app.overlap_bar.visible = False
    app.numbers_label.visible = edit
    app.plant_label.visible = scan
    app.scroll.scroll_y = 0
    app.window.frame.invalidate_raster()
    app.refresh_view()


def repair_actions(app):
    picks = app.repair_choices()
    app.actions.visible = bool(picks)
    if not picks:
        return
    notes = []
    for side, widget, pick in zip("AB", (app.edit_a, app.fix_button), picks):
        widget.enabled = pick.kind != "fixed" and (pick.kind != "restore" or app.mode == "Inspect")
        primary = widget.enabled
        highlight(widget, primary)
        if pick.kind == "restore":
            widget.text = "Preview restore" if widget.enabled else "Use Inspect"
        elif pick.kind == "fixed":
            widget.text = f"{side} fixed"
        else:
            widget.text = f"Edit {side}  #{pick.body}"
        if pick.note:
            notes.append(f"{side}  {pick.note}")
        widget.tooltip = f"#{pick.body}  {pick.note or 'Edit the design placement'}"
    app.repair_note.text = "\n".join(notes)
    app.repair_note.visible = bool(notes)


def paint_detail(app):
    row = app.selected_row
    data = p.evidence_card(row, app._region)
    status = data["status"]
    app.verdict.text = "MEASURE ONLY" if status == "NOT_APPLICABLE" else status
    app.verdict.style = {"font_size": 22, "color": COLOUR.get(status, p.CYAN)}
    app.objects.text = data["title"]
    app.metric_heading.text = "MAGNITUDE    /    " + data["metric_label"]
    app.metric.text = data["metric"]
    app.secondary.text = data["secondary"]
    points = data["location"]
    description = ("Interior point (m)" if row.get("regions") else "Nearest points (m)"
                   if len(points) == 2 else "Contact (m)" if points else "No verified point")
    app.location_heading.text = f"LOCATION    /    {description}"
    # Keep a sub-micrometre gap from looking like two identical nearest points.
    decimals = 9 if 0 < (row.get("surface_gap_m") or 0) < .001 else 6
    app.point_keys.visible = len(points) == 2
    app.point_table.visible = bool(points)
    for axis, widgets in enumerate(app.locations):
        for i, widget in enumerate(widgets):
            widget.visible = i < len(points)
            widget.text = f"{points[i][axis]:.{decimals}f}" if i < len(points) else ""
            widget.tooltip = f"{points[i][axis]:.16g} m" if i < len(points) else ""
    app.note.text = data["note"]
    app.note.visible = bool(data["note"])
    app.region_bar.visible = app.region_button.enabled
    app.fit_pair.visible = bool(row.get("regions") and app._poses)
    app.sync_pair_bar()
    app.overlap_bar.visible = app.only_button.enabled
    repair_actions(app)
    app.compare_bar.visible = app.compare_button.enabled
    app.back_button.text = "Plant" if app._column else "Back"
    if app.placing:
        app.back_button.text = "Back to edit"
    layout(app)


def scan_summary(app, status, text, scope, stats="", note=""):
    app.scan_status.text = text
    app.scan_status.style = {"font_size": 20, "color": COLOUR.get(status, p.CYAN)}
    app.scan_scope.text = scope
    app.scan_stats.text = stats
    app.scan_note.text = note
    app.scan_note.visible = bool(note)
    app.scan_stats.visible = bool(stats)
    app.scan_time.visible = app.bounds_button.visible = False


def scan_report(app, label, report):
    n = confirmed_count(report)
    pending = report["pending_count"]
    bounded = report["bounded_volume_count"]
    status = scan_state(report)
    note = []
    if pending:
        note.append(f"REVIEW   /   {pending:,} pending. " + ("Open Review for unresolved measurements."
                                               if len(report["rows"]) > 1 else "See Technical details."))
    if report["asset_issues"]:
        note.append(f"{len(report['asset_issues']):,} assets require review. See Technical details.")
    if status == "NO_CANDIDATES":
        note.append(empty_reason(report))
    elif app.demo.scenario.external:
        note.append("Policy scan. Measure checks physical overlap even within contact tolerance.")
    if n:
        note.append("Select a pair to inspect and adjust." if not app._comparison else "Select a pair to see where and how much.")
    title = (NO_CANDIDATES_LABEL if status == "NO_CANDIDATES"
             else f"{status}    /    {n} violation{'s' if n != 1 else ''}")
    scan_summary(app, status, title,
                 f"{label}    /    {report['pose_kind']}    /    REV {report['revision']}\n"
                 "All floors, including cross-floor pairs. Visibility affects display only.",
                 f"{report['objects']:,} objects    /    {report['candidates']:,} exact queries\n"
                 f"{report['possible_pairs']:,} possible pairs", "\n".join(note))
    if bounded:
        app.bounds_button.visible = True
        app.bounds_button.text = f"View volume upper bounds   ({bounded:,})"
        app.bounds_button.style = {"Button.Label": {"color": p.GOLD}}


def motion_summary(app, reply):
    app.path_label.text = app.end_status.text = app.progress.text = ""
    status = reply.status if reply else "READY"
    if app.frame and status == "CLEAR" and app.frame["end_status"] != "CLEAR":
        status = app.frame["end_status"]
    app.status_label.text = status
    app.status_label.style = {"font_size": 22, "color": COLOUR.get(status, p.CYAN)}
    if reply is None:
        app.reason_label.text = "Drag in the viewport or enter XYZ in mm."
        app.progress.text = "W  XYZ handles     F  Focus     Esc  Cancel"
    app.path_label.visible = app.end_status.visible = bool(app.frame)
    if not app.frame:
        return
    frame = app.frame
    end = frame["end_status"]
    app.end_status.text = f"Target: {end}    /    {len(frame['affected'])} affected"
    app.end_status.style = {"font_size": 15, "color": COLOUR.get(end, p.WHITE)}
    if app.mode == "Layout":
        app.path_label.text = f"Whole plant: {frame['before_count']} -> {frame['after_count']} violations"
    elif not frame["path_checked"]:
        app.path_label.text = "Path not checked"
    else:
        app.path_label.text = f"Path: {frame['path_status']}"
        if reply.status == "BLOCKED" and reply.proven_mm is not None:
            app.path_label.text += f"    /    Proven clear: {reply.proven_mm:.3f} mm"
    app.progress.text = "Preview only. Release to finish checking."

