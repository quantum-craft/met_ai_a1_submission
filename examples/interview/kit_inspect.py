"""Exercise Inspect with real Kit widgets in the independent --no-window process."""
import time

import numpy as np

from kit_measure import pointer
from presentation import row_key


def check_inspect(a, update, shot=lambda _: None):
    def frames(n=6):
        for _ in range(n):
            update()

    def done():
        end = time.monotonic() + 60
        while "CHECKING" in a.scans.states.values():
            assert time.monotonic() < end, a.scan_note.text
            update()
        frames()
        assert a._report is not None, a.scan_note.text

    def preserved(pose):
        frames()
        for x, y in zip(a.camera_pose(), pose):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-4)

    def target():
        return row_key(a.selected_row)

    click, _, _ = pointer(frames)
    whole, group = "all", "equipment_structure"
    a.scroll.scroll_y = 0
    frames()
    click(a.scan_all)
    done()
    first = a.scans.records[whole]
    assert first.report is a._report and len(a.rows) == 12
    assert first.report["inventory_ms"] > 0 and first.report["detail_ms"] > 0
    assert "All floors" in a.scan_scope.text and "Total" in a.scan_time.text
    keys = list(map(row_key, a.rows))
    a.check_plant(whole, background=True)
    job = a.scans.records[whole]
    assert job.serial > first.serial and not a.scan_all.enabled and not a.rows
    a.check_plant(whole, background=True)
    assert a.scans.records[whole] is job
    a.check_plant(group, background=True)
    done()
    assert a.scans.active == group and a._report["scope"] == group and len(a.rows) == 1
    assert all(a.scans.states[s] == "BLOCKED" for s in (whole, group))
    a.show_row(0)
    assert a.pair_index.text == "Pair 1 / 1" and a.region_bar.visible
    assert not a.prev_pair.enabled and not a.next_pair.enabled
    a.back()
    a.check_plant(whole, background=True)
    done()
    assert list(map(row_key, a.rows)) == keys
    serial = a.scans.records[whole].serial
    print("[inspect] queued scopes, recheck", a.scan_time.text, flush=True)
    shot("inspect")
    assert a.bounds_button.visible
    click(a.bounds_button)
    assert a._category == "Bounds" and len(a.visible_buttons) == a._report["bounded_volume_count"]
    a.show_row(next(iter(a.visible_buttons)))
    assert "Upper bound" in a.note.text and a.verdict.text == "BLOCKED"
    assert "Gap" in a.pair_label.text
    shot("bound")
    a.back()
    a.reset_filter()
    multi = next(k for k, r in enumerate(a.rows) if len(r["regions"]) > 1)
    pose = a.camera_pose()
    a.show_row(multi-1)
    frames()
    a.measure_ui.set_mode("ghost")
    token = a._pair_token
    frames()
    click(a.next_pair)
    assert target() == keys[multi] and a.region_bar.visible and a._region == 0, (target(), a.pair_index.text, a.alert.text)
    a.step_pair(1, token)
    assert target() == keys[multi]
    a.measure_ui.set_mode("isolate")
    frames()
    shot("first")
    click(a.region_button)
    assert a._region == 1 and target() == keys[multi]
    frames()
    shot("second")
    a.next_region()
    assert a._region == 2 and target() == keys[multi]
    shot("third")
    # Simulate an independent orbit and change in focal length, then hold all three.
    eye, aim, focal = a.camera_pose()
    a._camera(np.asarray(eye) + [.55, -.8, .35], aim, focal * .89)
    frames()
    moved = a.camera_pose()
    for method, name in ((a.intersection_only, "only"), (a.intersection_only, "pair"),
                         (a.toggle_intersection, "hidden"), (a.toggle_intersection, "shown")):
        method()
        preserved(moved)
        assert a._region == 2
        shot(name)
    a.measure_ui.set_mode("ghost")
    preserved(moved)
    shot("ghost")
    a.fit_pair_view()
    frames()
    shot("fit")
    click(a.next_pair)
    assert target() == keys[multi+1] and not a.region_bar.visible and a._region == 0
    assert a.view.background_mode == "ghost"
    click(a.prev_pair)
    assert target() == keys[multi] and a._region == 0 and a.view.background_mode == "ghost"
    a.back()
    preserved(pose)
    a.filter_rows("Short")
    path = a.results.indices
    assert len(path) == 4
    a.result_query.model.set_value("draft query not submitted")
    a.show_row(path[0])
    assert not a.prev_pair.enabled
    for k in path[1:]:
        a.step_pair(1)
        assert target() == keys[k]
    assert not a.next_pair.enabled
    a.back()
    assert a.results.query == "" and a._category == "Short"
    a.find_results()
    assert not a.visible_buttons and not a.pair_bar.visible
    a.reset_filter()
    a.filter_rows("Review")
    assert len(a.results.indices) == 1
    a.reset_filter()
    assert a.scans.records[whole].serial == serial
    a.measure_ui.detail_mode = "isolate"
    a.scroll.scroll_y = 0
    frames()
    print("[inspect] bounds, pair order, regions and camera passed", flush=True)


def check_external(a, update, shot=lambda _: None):
    """Use unrelated IDs, sorted pages and bound callbacks from the previous load."""
    import json
    from pathlib import Path
    import sys
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from verify_generality import generate
    finally:
        sys.path.pop(0)

    def frames(n=8):
        for _ in range(n):
            update()

    def done():
        end = time.monotonic() + 60
        while "CHECKING" in a.scans.states.values():
            assert time.monotonic() < end
            update()
        frames()

    click, _, _ = pointer(frames)
    data, gaps = generate(seed=5089)
    # Compute the expected set from the independent fixture oracle before renaming.
    expected = {n for n, obj in enumerate(data["objects"])
                if obj["role"] == "precision" and gaps[int(obj["id"][1:])] > 30}
    for n, obj in enumerate(data["objects"]):
        obj.update(id=f"unit-{n:05d}", floor=6 + 3*obj["floor"])
    with TemporaryDirectory() as temp:
        path = Path(temp) / "alternate.json"
        path.write_text(json.dumps(data), encoding="utf8")
        a.check_plant(background=True)
        old = a.scans.records["all"]
        a.demo.open_plant(path)
        a._mount(False, "Inspect")
        assert not old.current(a.inspector) and not a.visible_buttons
        a.show_outside()
        a.check_plant(background=True)
        done()
        assert len(a.rows) == 1000 and a._report["objects"] == 10000
        a.sort_order.set_value(2)
        a.result_query.model.set_value("unit-")
        a.find_results()
        assert len(a.results.indices) == 1000
        run = a.scans.records["all"]
        for pos in (19, 819):
            prev, page = a.results.at(pos)
            nxt, after = a.results.at(pos+1)
            a.go_page(page)
            token = a._rows_token
            a.show_row(prev)
            frames()
            assert a.next_pair.enabled
            click(a.next_pair)
            assert a.page_no == after and row_key(a.selected_row) == row_key(a.rows[nxt])
            a.show_row(prev, token)
            assert row_key(a.selected_row) == row_key(a.rows[nxt])
            click(a.prev_pair)
            assert a.page_no == page and row_key(a.selected_row) == row_key(a.rows[prev])
            click(a.back_button)
            frames(16)
            assert not a._detail and a.page_no == page and a.sort_order.as_int == 2
            assert a.result_query.model.as_string == "unit-"
            button = a.visible_buttons[prev]
            for pane in (a.rows_frame, a.scroll):
                dy = button.screen_position_y - pane.screen_position_y
                assert -1 <= dy and dy+button.computed_height <= pane.computed_height + 1, (
                    pos, dy, pane.computed_height, pane.scroll_y, pane.scroll_y_max)
            if pos == 819:
                shot("returned")
            click(button)
            assert row_key(a.selected_row) == row_key(a.rows[prev])
            a.step_pair(1)
            frames()
            if pos == 819:
                shot("nextpage")
            a.back()
            frames(12)
            assert a.page_no == after
        a.show_row(a.results.indices[-1])
        assert not a.next_pair.enabled
        a.back()
        assert a.page_no == 50 and a.scans.records["all"] is run
        print("[inspect] external 20/21, 820/821, last, Back and scroll passed", flush=True)
        a.scroll.scroll_y = 0
        a.check_plant(background=True)
        frames(2)
        if "CHECKING" in a.scans.states.values():
            shot("checking")
        done()
        assert a.scans.records["all"].serial > run.serial
        with patch("scan_jobs.fc.plant_details", side_effect=ValueError("test failure")):
            a.check_plant(background=True)
            done()
        assert a.scans.states["all"] == "REVIEW" and "test failure" in a.scan_note.text and not a.rows
        shot("failure")
        a.check_plant(background=True)
        done()
        assert len(a.rows) == 1000 and a.scans.states["all"] == "BLOCKED"
        print("[inspect] error and retry passed", flush=True)

        from kit_measure import check_unranked
        check_unranked(a, update, expected, shot)

        workshop = Path(__file__).resolve().parents[1] / "plants" / "workshop.json"
        data = json.loads(workshop.read_text(encoding="utf8"))
        data["objects"].reverse()
        for i, obj in enumerate(data["objects"]):
            obj["id"] = f"alternate-{i}"

        def load():
            path.write_text(json.dumps(data), encoding="utf8")
            a.demo.open_plant(path)
            a._mount(False, "Inspect")
            a.show_outside()

        def scan(scope, expected):
            a.check_plant(scope, background=True)
            done()
            report = a._report
            assert report["scope"] == scope and a.scans.states[scope] == expected
            button = a.scan_all if scope == "all" else a.scan_building
            label = expected.replace("_", " ")
            assert button.enabled and label in button.text.upper(), button.text
            assert label in a.scan_status.text.upper(), a.scan_status.text
            if expected == "NO_CANDIDATES":
                assert report["possible_pairs"] == 0 and not a.rows
                assert "CLEAR" not in (button.text + a.scan_status.text).upper()
            return report

        load()
        scan("all", "BLOCKED")
        _check_reveal(a, frames)

        # Both cases have zero exact queries. Only one has pairs to check.
        post = next(obj for obj in data["objects"] if obj["role"] == "structure")
        post["position"][0] += 100.
        load()
        far = scan("equipment_structure", "CLEAR")
        assert far["possible_pairs"] > 0 and far["candidates"] == 0
        data["objects"].remove(post)
        load()
        scan("equipment_structure", "NO_CANDIDATES")
        shot("empty_scope")
        scan("all", "CLEAR")
        assert a.scans.states["equipment_structure"] == "NO_CANDIDATES"
        scan("equipment_structure", "NO_CANDIDATES")
        data["objects"] = [obj for obj in data["objects"] if obj["role"] == "precision"]
        load()
        assert scan("all", "NO_CANDIDATES")["objects"] == 1
        print("[inspect] empty scopes and distant candidates passed", flush=True)

        # The warning must survive a scan but disappear on opening a local plant.
        data = json.loads(workshop.read_text(encoding="utf8"))
        data["name"] = "精密設備區"
        for i, obj in enumerate(data["objects"]):
            obj["id"] = f"零件-{i}"
            obj["position"][1] -= 2_712_000.
        load()
        assert a.import_notice.visible and "site origin" in a.import_notice.text
        assert data["name"] in a.scenario_label.text
        mapped = scan("all", "BLOCKED")
        assert mapped["pending_count"] and "REVIEW" in a.scan_note.text
        assert a.import_notice.visible and a.import_notice.computed_height > 0
        shot("mapped")
        data = json.loads(workshop.read_text(encoding="utf8"))
        load()
        assert not a.import_notice.visible
        _check_glyphs(frames)
        print("[inspect] coordinate warning, mixed verdicts and font checks passed", flush=True)


def _check_glyphs(frames):
    from kit_fonts import system_font
    if system_font() is None:
        return
    import omni.ui as ui
    window = ui.Window("Font check", width=220, height=96)
    try:
        with window.frame:
            with ui.VStack(height=0):
                with ui.HStack(width=0):
                    name = ui.Label("設備支柱")
                with ui.HStack(width=0):
                    fallback = ui.Label("????")
        frames()
        assert name.computed_content_width > fallback.computed_content_width > 0
    finally:
        window.destroy()
        frames()


def _check_reveal(a, frames):
    """A drawing toggle must leave the user's temporary visibility cut intact."""
    def visible():
        return {i for i in range(len(a.demo.scenario.model)) if a.view.visible_body(i)}

    a.show_row(next(i for i, row in enumerate(a.rows) if row["regions"]))
    ui = a.measure_ui
    ui.set_mode("ghost")
    frames()
    before = visible()
    ui.reveal_pair()
    shown = visible()
    assert shown < before and a.view.reveal is not None
    pose, rev = a.camera_pose(), a.demo.revision
    pair, region, metric = row_key(a.selected_row), a._region, a.metric.text
    for toggle, button, caption in (
            (a.toggle_intersection, a.show_button, "Show overlap"),
            (a.toggle_intersection, a.show_button, "Hide overlap"),
            (a.intersection_only, a.only_button, "Show pair"),
            (a.intersection_only, a.only_button, "Overlap only")):
        toggle()
        frames()
        assert button.text == caption
        assert a.demo.revision == rev and row_key(a.selected_row) == pair
        assert (a._region, a.metric.text) == (region, metric)
        for actual, expected in zip(a.camera_pose(), pose):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
        if a._only:
            assert not visible()
        else:
            assert a.view.background_mode == "ghost" and visible() == shown
            assert ui.reveal.text == "Undo reveal"
    ui.reveal_pair()
    assert visible() == before and ui.reveal.text == "Reveal pair"
    ui.reveal_pair()
    assert visible() == shown
    a.back()
    frames()
    assert a.view.reveal is None and visible() == before and a.demo.revision == rev
    print("[inspect] ghost reveal, overlap toggles, undo and Back passed", flush=True)
