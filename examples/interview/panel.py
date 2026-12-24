"""Docked controls. Keep actions outside the scrolling evidence pane."""
import omni.ui as ui

import presentation as p
from coordinates import STEPS_UM


def button(text, action, **kwargs):
    return ui.Button(text, clicked_fn=action, **kwargs)


def caption(text="", color=p.WHITE, size=14):
    return ui.Label(text, height=0, word_wrap=True, style={"color": color, "font_size": size})


def strip():
    return ui.HStack(height=26, spacing=4)


def movement(app):
    inputs = app.inputs
    with strip():
        app.rail_button = button("Rail", inputs.use_rail)
        app.xyz_button = button("XYZ handles", inputs.select)
        app.frame_button = button("Focus  (F)", inputs.focus)
        app.coord_button = button("Offset (mm)", inputs.switch_units)
        app.coord_button.tooltip = "Switch between world position and displacement from the initial pose"
    app.fields = []
    with strip():
        for axis, colour in zip("XYZ", (p.RED, p.GREEN, p.CYAN)):
            ui.Label(axis, width=14, style={"color": colour})
            field = ui.StringField()
            field.model.add_begin_edit_fn(inputs.begin_field)
            field.model.add_value_changed_fn(inputs.edited)
            field.model.add_end_edit_fn(inputs.end_field)
            field.tooltip = "Millimetres or um. Enter previews only. Esc discards the draft."
            app.fields.append(field)
        app.apply_button = button("Apply", inputs.apply, width=60)
    with strip():
        app.step_buttons = {}
        for um in STEPS_UM:
            app.step_buttons[um] = button(f"{um / 1000:g}", lambda v=um: inputs.set_step(v))
    with strip():
        app.lock_buttons = {axis: button(axis, lambda a=axis: inputs.lock(a), width=31) for axis in "XYZ"}
        app.key_label = ui.Label("", style={"font_size": 13, "color": p.CYAN})
        app.key_label.tooltip = "Arrows: X / Y. Page Up & Down: Z. Shift: 10x. Locked: Left & Right."
    app.coord_note = caption(color=p.MUTED, size=13)


def build(app):
    w = app.window = ui.Window("fabclash", width=540, height=930)
    w.frame.set_style({
        "Button": {"background_color": 0xFF443934, "border_radius": 4},
        "Button:hovered": {"background_color": 0xFF655446},
        "Button:pressed": {"background_color": 0xFF836D41},
        "Button.Label": {"color": p.WHITE, "font_size": 14},
        "Button:disabled": {"background_color": 0xFF332E2C},
        "Button.Label:disabled": {"color": 0xFF827A72},
        "Field": {"background_color": 0xFF24201E, "color": p.WHITE},
    })
    with w.frame:
        with ui.VStack(spacing=5):
            with ui.HStack(height=23):
                ui.Label("  FABCLASH    /    3D  LAYOUT", style={"font_size": 15, "color": p.CYAN})
                app.rev_badge = ui.Label("", width=0, style={"color": p.MUTED})
            app.tabs = {}
            with ui.HStack(height=32, spacing=4):
                for mode in ("Inspect", "Move", "Layout", "Measure"):
                    app.tabs[mode] = button(mode, lambda x=mode: app.switch_mode(x))
                app.tabs["Layout"].tooltip = "Revise the design. Only the destination is checked."
                app.tabs["Move"].tooltip = "Check the entire transport path and the destination."
            app.scenario_label = caption(color=p.MUTED, size=13)
            app.inspect_bar = ui.VStack(height=0, spacing=4)
            with app.inspect_bar:
                with strip():
                    button("As designed", lambda: app.open_scan("clean"))
                    button("11 design errors", lambda: app.open_scan("injected"))
                with strip():
                    button("Check whole plant", app.check_plant)
                    button("Equipment x building", lambda: app.check_plant("equipment_structure"))
                with strip():
                    app.compare_button = button("Compare layout", app.compare_layout)
                    app.original_button = button("Original", app.original)
                    app.cuda_button = button("CPU / CUDA", app.compare_cuda)
            app.move_bar = ui.VStack(height=0, spacing=4)
            with app.move_bar:
                with strip():
                    for name, title in (("move", "Machine + 15"), ("injected", "Stair #13692"),
                                        ("instrument", "Foreign pipe"), ("review", "No proof")):
                        button(title, lambda n=name: app.open_subject(n)).tooltip = "Open a fresh scenario"
                with strip():
                    app.commit_button = button("Commit", app.commit)
                    app.cancel_button = button("Cancel", app.cancel)
                    app.end_button = button("End pose only", app.end_pose_only)
                movement(app)
                app.offset_label = caption("Offset from home (mm)   /   Drag the blue rail or slider", p.CYAN, 13)
                app.slider = ui.FloatSlider(min=0., max=1000., height=24, format="%.3f")
                app.slider.model.add_value_changed_fn(app._slider_moved)
                app.slider.model.add_begin_edit_fn(app._slider_began)
                app.slider.model.add_end_edit_fn(app._slider_ended)
                app.off_rail_label = caption("Multi-axis or outside rail range. Use XYZ or a rail preset.", p.GOLD, 13)
                app.preset_buttons = strip()
                with strip():
                    app.rule_button = button("Pipe rule 40 mm", app.tighten_rule)
                    app.replay_button = button("Replay commit", app.replay)
                    button("Reset scenario", lambda: app.open_subject(app.demo.scenario.name))
            app.measure_bar = ui.VStack(height=0, spacing=4)
            with app.measure_bar:
                caption("COLUMN TEST    /    25 mm required", p.CYAN, 13)
                with strip():
                    for gap in (24999, 25000, 25001):
                        button(f"{gap/1000:.3f} mm", lambda n=gap: app.measure_column(n))
                with strip():
                    ui.Label("Gap (um)", width=76)
                    app.gap_field = ui.IntField()
                    button("Measure gap", lambda: app.measure_column(app.gap_field.model.as_int))
                with strip():
                    ui.Label("Plant IDs", width=76)
                    app.id_a, app.id_b = ui.IntField(), ui.IntField()
                    button("Measure IDs", app.measure_ids)
                for field in (app.gap_field, app.id_a, app.id_b):
                    field.model.add_begin_edit_fn(app.inputs.begin_field)
                    field.model.add_end_edit_fn(app.inputs.end_field)
            ui.Line(height=2, style={"color": 0xFF655546})
            app.view_buttons = strip()
            with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                with ui.VStack(height=0, spacing=5):
                    app.alert = caption(color=p.GOLD)
                    app.motion_summary = ui.VStack(height=0, spacing=3)
                    with app.motion_summary:
                        app.status_label = ui.Label("", height=27, style={"font_size": 22})
                        app.reason_label = caption()
                        app.numbers_label = caption(color=p.MUTED, size=13)
                        app.end_label = caption(color=p.CYAN)
                    app.plant_label = caption()
                    app.layout_label = caption(color=p.CYAN)
                    app.detail_box = ui.VStack(height=0, spacing=4)
                    with app.detail_box:
                        with strip():
                            app.focus_button = button("Focus", app.focus)
                            app.isolate_button = button("Isolate", app.isolate)
                            app.back_button = button("Back", app.back)
                        with strip():
                            app.show_button = button("Hide overlap", app.toggle_intersection)
                            app.only_button = button("Overlap only", app.intersection_only)
                            app.region_button = button("Next region", app.next_region)
                    app.pair_label = caption()
                    app.legend_label = caption(color=p.MUTED, size=13)
                    app.rows_title = caption(color=p.CYAN, size=13)
                    app.filters = strip()
                    with app.filters:
                        for category in p.FILTERS:
                            button(category, lambda c=category: app.filter_rows(c))
                    app.rows_frame = ui.ScrollingFrame(height=175,
                        horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF)
                    with ui.HStack(height=22, spacing=6):
                        app.volumes = ui.CheckBox(width=20)
                        ui.Label("Show work areas and keep-out volumes")
                    app.volumes.model.add_value_changed_fn(lambda m: app.view.show_volumes(m.as_bool))
                    app.revision_label = caption(color=p.MUTED, size=13)
                    app.picture_label = caption(color=p.MUTED, size=13)
                    ui.Spacer(height=7)


def mode(app, name):
    app.mode = name
    app.inspect_bar.visible = name == "Inspect"
    app.move_bar.visible = app.motion_summary.visible = app.placing
    app.commit_button.text = "Commit layout" if name == "Layout" else "Commit"
    app.commit_button.tooltip = ("Update design only. No transport path is checked."
                                 if name == "Layout" else "Recheck path and endpoint before moving")
    app.end_button.text = "Check target" if name == "Layout" else "End pose only"
    app.measure_bar.visible = name == "Measure"
    for tab, button_widget in app.tabs.items():
        button_widget.style = ({"background_color": 0xFF77602B, "color": p.WHITE}
                               if name == tab else {"background_color": 0xFF443934})
