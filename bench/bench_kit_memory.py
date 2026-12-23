r"""Windows Kit viewport memory soak. Run with Isaac Sim's python.bat.
Usage: C:\isaacsim\python.bat -B bench\bench_kit_memory.py OUT_DIR [--texture-control | --panel | --layout | --inspection]
Workload uses the actual app's startup and callbacks. No pointer injection.
Default: layout and scenario workloads. --layout skips the scenario workload.
--texture-control: drive ONLY the texture directly, bypassing the fit policy.
--panel: alternate the dock width with a delay after each change.
--inspection: repeat selections and visibility changes with and without resizing.
Use a fresh folder. Check for SOAK DONE in stdout as Kit may exit with zero on error.
"""
from pathlib import Path
import csv
import ctypes as ct
import os
import sys
import time

U, Q, P = ct.c_uint32, ct.c_uint64, ct.c_void_p
MiB = 2**20


# Native Windows SDK d3dkmthk.h. Only query the current process on node 0.
class Adapter(ct.Structure):
    _fields_ = [(name, U) for name in ("handle", "low", "high", "sources", "precise")]


class Adapters(ct.Structure):
    _fields_ = [("n", U), ("ptr", ct.POINTER(Adapter))]


class Segment(ct.Structure):
    _fields_ = [("process", P), ("adapter", U), ("group", U), ("budget", Q),
                ("used", Q), ("reserved", Q), ("available", Q), ("index", U)]


class RAM(ct.Structure):
    _fields_ = [("size", U), ("faults", U)] + [(name, ct.c_size_t) for name in
        ("peak", "working", "pp", "p", "pnp", "np", "pf", "peakpf", "private")]


class Board(ct.Structure):
    _fields_ = [("total", Q), ("free", Q), ("used", Q)]


def check(status):
    if status:
        raise RuntimeError(f"Memory query failed: {status:#x}")


class Memory:
    def __init__(self):
        self.gdi = ct.WinDLL("gdi32")
        self.psapi = ct.WinDLL("psapi")
        self.adapters = (Adapter * 16)()
        group = Adapters(len(self.adapters), self.adapters)
        check(self.gdi.D3DKMTEnumAdapters2(ct.byref(group)))
        self.handles = [a.handle for a in self.adapters[:group.n]]
        self.nvml = ct.WinDLL("nvml.dll")
        check(self.nvml.nvmlInit_v2())
        self.card = P()
        check(self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.card)))

    def close(self):
        for h in self.handles:
            self.gdi.D3DKMTCloseAdapter(ct.byref(U(h)))
        self.nvml.nvmlShutdown()

    def read(self):
        gpu = []
        for i in (0, 1):
            total = 0
            for h in self.handles:
                seg = Segment(None, h, i)
                check(self.gdi.D3DKMTQueryVideoMemoryInfo(ct.byref(seg)))
                total += seg.used
            gpu.append(total)
        ram, card = RAM(), Board()
        if not self.psapi.GetProcessMemoryInfo(P(-1), ct.byref(ram), ct.sizeof(ram)):
            raise ct.WinError()
        check(self.nvml.nvmlDeviceGetMemoryInfo(self.card, ct.byref(card)))
        return [round(v / MiB, 3) for v in (*gpu, ram.private, ram.working, card.used, card.free)]


def run(app, kit, path, mode):
    import carb
    import omni.appwindow
    import omni.ui as ui
    window = omni.appwindow.get_default_app_window()
    w, h = window.get_size()
    memory = Memory()
    t0 = time.perf_counter()
    print("SOAK start", os.getpid(), w, h, "adapters", memory.handles, flush=True)
    settings = carb.settings.get_settings()
    print("SOAK multi-tick / NGX / AA / DPI", settings.get("/rtx/hydra/supportMultiTickRate"),
          settings.get("/ngx/enabled"), settings.get("/rtx/post/aa/op"), ui.Workspace.get_dpi_scale(), flush=True)
    print("SOAK light bounces", settings.get("/rtx/rtpt/maxBounces"), flush=True)
    frame, updates, last, previous = 0, 0, 0, None
    try:
        with path.open("x", newline="", encoding="utf-8", buffering=1) as f:
            out = csv.writer(f)
            out.writerow(("time sec phase cycle point frames updates width height render_w render_h "
                          "local_MiB nonlocal_MiB private_MiB working_MiB board_MiB free_MiB "
                          "pane_w pane_h delivered_w delivered_h handle").split())

            def sample(point):
                nonlocal last
                last = time.perf_counter()
                w1, h1 = window.get_size()
                res = tuple(app.viewport.resolution)
                pane = app.viewport_window.frame
                info = app.viewport.frame_info or {}
                delivered = info.get("resolution", (0, 0))
                mem = memory.read()
                row = [time.strftime("%H:%M:%S"), round(last-t0, 2), phase, cycle, point, frame, updates,
                       w1, h1, *res, *mem, pane.computed_width, pane.computed_height,
                       *delivered, info.get("viewport_handle")]
                out.writerow(row)
                if point != "sample":
                    print("SOAK", *row, flush=True)
                    if mode != "--texture-control":
                        app.check_viewport_fit()
                    elif delivered != res:
                        raise RuntimeError("Requested texture was not rendered")
                if mem[-1] < min(3300, 0.2 * (mem[-1] + mem[-2])) or mem[2] > 18500:
                    raise MemoryError("Stopping well before memory exhaustion")
                return mem[0]

            def pump(n=0, seconds=0):
                nonlocal frame, updates, previous
                end = time.perf_counter() + seconds
                while n > 0 or time.perf_counter() < end:
                    if not kit.is_running():
                        raise RuntimeError("Kit window closed")
                    kit.update()
                    n -= 1
                    updates += 1
                    info = app.viewport.frame_info
                    if info and info is not previous:
                        frame += 1
                        previous = info
                    if time.perf_counter() - last >= 1:
                        sample("sample")

            cycle, phase = 0, "warmup"
            pump(seconds=10)
            print("SOAK frame keys", list(app.viewport.frame_info), flush=True)
            app.check_plant()
            pump(seconds=3)
            initial = app.check_viewport_fit()
            base = sample("base")
            panel = ui.Workspace.get_window("fabclash")
            viewport = ui.Workspace.get_window("Viewport")
            dock = panel.dock_id
            original = ui.Workspace.get_dock_id_width(dock)
            if mode == "--inspection":
                # Hold the data and camera fixed at every comparison point.
                pairs = ((11496, 13692), (220, 11682), (15231, 25485), (420, 11698))
                index = {(r["a"], r["b"]): i for i, r in enumerate(app.rows)}
                count = sum(1 for _ in app.stage.Traverse())
                print("SOAK starting prim count", count, flush=True)
                for phase in ("select", "select_resize"):
                    for cycle in range(1, 13):
                        if phase == "select_resize":
                            window.resize(w - 28 - cycle * 14, h - 6 - cycle * 8)
                            pump(20)
                            if app.check_viewport_fit() == initial:
                                raise AssertionError("Expected a distinct viewport size")
                        for _ in range(5):
                            for pair in pairs:
                                app.show_row(index[pair])
                                pump(2)
                                if pair == pairs[0]:
                                    app.next_region()
                                    pump(2)
                                    app.intersection_only()
                                    pump(2)
                                if pair != pairs[-1]:
                                    app.toggle_intersection()
                                    pump(2)
                                    app.toggle_intersection()
                                    pump(2)
                            app.back()
                            pump(3)
                        if phase == "select_resize":
                            window.resize(w, h)
                        pump(55)
                        if (app.check_viewport_fit() != initial or app.stage.GetPrimAtPath("/World/Inspection")
                                or app.stage.GetPrimAtPath("/World/pair") or sum(1 for _ in app.stage.Traverse()) != count):
                            raise AssertionError("Inspection did not restore the original stage and viewport")
                        sample("home")
                    pump(seconds=5)
                    sample("idle")
                if not frame:
                    raise RuntimeError("No new render info")
                print("SOAK DONE", flush=True)
                return
            if mode == "--panel":
                pane = app.viewport_window.frame
                start = pane.computed_width
                phase = "panel"
                for cycle in range(1, 13):
                    for point, shift in (("small", 80), ("home", 0)):
                        ui.Workspace.set_dock_id_width(dock, original + shift)
                        pump(seconds=1.5)
                        print("SOAK pane width", start, pane.computed_width, flush=True)
                        if (abs(pane.computed_width - start) > 10) != bool(shift):
                            raise RuntimeError("Panel did not change the viewport as expected")
                        sample(point)
                phase, cycle = "rest", 0
                pump(seconds=60)
                sample("end")
                print("SOAK DONE", flush=True)
                return
            if mode == "--texture-control":
                # Deliberately bypass the UI, in this test process only.
                # No window resizing. Check for retention after the same size returns.
                phase = "texture"
                for cycle in range(1, 13):
                    for point, width in (("small", initial[0] - 80), ("home", initial[0])):
                        target = (width, initial[1])
                        app.viewport_window.viewport_widget.resolution = target
                        pump(seconds=1.5)
                        if tuple(app.viewport.resolution) != target:
                            raise RuntimeError("Control resize did not take effect")
                        used = sample(point)
                    if used - base > 1200:
                        raise MemoryError("Growth guard: over 1200 MiB at the same size")
                phase, cycle = "rest", 0
                pump(seconds=60)
                sample("end")
                print("SOAK DONE", flush=True)
                return
            # Do not let a cache keyed by resolution pass a two-size test.
            phase = "distinct"
            sizes = set()
            for cycle in range(1, 241):
                shift = 1 + (cycle * 97) % 241
                ui.Workspace.set_dock_id_width(dock, original + shift)
                pump(16)
                sizes.add(app.check_viewport_fit())
                if sample("size") - base > 1500:
                    raise MemoryError("Growth guard: over 1500 MiB despite smaller viewport")
            if len(sizes) < 180:
                raise RuntimeError(f"Only {len(sizes)} distinct resolutions, check the layout")
            ui.Workspace.set_dock_id_width(dock, original)
            pump(24)
            sample("home")
            phase = "resize"
            for cycle in range(1, 13):
                # Shrink then expand through identical widths. Same frame at each checkpoint.
                for dx in (*range(4, 241, 4), *range(236, -1, -4)):
                    window.resize(w - dx, h - dx // 2)
                    pump(2)
                    if dx == 240:
                        pump(16)
                        if app.check_viewport_fit() == initial:
                            raise RuntimeError("Viewport did not shrink")
                        sample("small")
                pump(24)
                if app.check_viewport_fit() != initial:
                    raise RuntimeError("Viewport did not return to its original size")
                sample("home")
            phase = "dock"
            for cycle in range(1, 13):
                viewport.undock()
                pump(24)
                if viewport.docked:
                    raise RuntimeError("Undock failed")
                sample("float")
                for side in ("TOP", "LEFT", "BOTTOM", "RIGHT"):
                    viewport.dock_in(panel, getattr(ui.DockPosition, side), 0.67)
                    pump(32)
                    if not viewport.docked or viewport.dock_id == panel.dock_id:
                        raise RuntimeError(f"Dock {side} failed")
                    sample(side)
            phase, cycle = "rest1", 0
            pump(seconds=60)
            sample("end")
            if mode == "--layout":
                print("SOAK DONE", flush=True)
                return
            for cycle in range(1, 13):
                phase = "injected"
                app.open("injected")
                app.check_plant()
                assert len(app.rows) == 12
                pump(30)
                app.show_row(11)
                pump(30)
                app.look("Outside")
                pump(30)
                sample("outside")
                phase = "move"
                app.open("move")
                app.drag_view()
                pump(30)
                for mm in range(0, 1000, 5):
                    app.slider.model.set_value(float(mm))
                    pump(1)
                sample("drag")
                phase = "clean"
                app.open("clean")
                app.check_plant()
                assert not app.rows
                pump(seconds=2)
                sample("home")
            phase, cycle = "rest2", 0
            pump(seconds=90)
            sample("end")
            if frame == 0:
                raise RuntimeError("No new render info")
            print("SOAK DONE", flush=True)
    finally:
        memory.close()


if __name__ == "__main__":
    modes = ("--texture-control", "--panel", "--layout", "--inspection")
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in modes):
        raise SystemExit(__doc__)
    mode = sys.argv[2] if len(sys.argv) == 3 else ""
    source = Path(__file__).resolve().parents[1] / "examples" / "interview" / "app.py"
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    os.chdir(folder)
    sys.argv = [str(source), "--scenario", "injected" if mode == "--inspection" else "clean"]
    sys.path.insert(0, str(source.parent))
    from app import create_app, kit
    try:
        run(create_app(), kit, folder / "usage.csv", mode)
    except Exception:
        import traceback
        traceback.print_exc()
        print("SOAK FAILED", flush=True)
    finally:
        kit.close()
