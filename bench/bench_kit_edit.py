r"""Kit update latency proxies for M4, on Windows with an NVIDIA GPU.

C:\isaacsim\python.bat -B bench\bench_kit_edit.py OUT_DIR
Requires a fresh output directory. Look for EDIT DONE, not just exit code 0.
"""
import csv
from pathlib import Path
import sys
import os
import time

from bench_kit_memory import Memory


def run(app, kit):
    import numpy as np
    import carb
    import omni.ui as ui

    mem = Memory()
    samples = []

    def frames(n):
        for _ in range(n):
            kit.update()

    def record(phase, cycle, target, start):
        # Read counters only after the timing boundary. A sampled maximum can
        # miss a brief peak inside an update or transaction.
        elapsed = 1000 * (time.perf_counter() - start)
        pending = 0
        if phase != "commit_update":
            expected = "CLEAR" if target[0] == 180. else "BLOCKED"
            if (not app.frame or app.frame["xyz_mm"] != target or app.reply.status != expected
                    or not app.motion.is_current(app.frame["target_id"])
                    or len(app.frame["affected"]) != (0 if expected == "CLEAR" else 14)):
                raise RuntimeError(f"wrong or stale preview at {target}")
        if phase == "release_details":
            pending = sum(not row["complete"] for row in app.rows)
            if (pending or len(app.rows) != 14 or app._rows_snapshot is None
                    or app._rows_snapshot.context()["target_id"] != app.frame["target_id"]
                    or any(not row["overlap_m3"] for row in app.rows)):
                raise RuntimeError("missing or stale measurements")
        if cycle < 0:
            return
        local = mem.read()[0]
        samples.append((phase, cycle, *target, elapsed, app.reply.status, pending,
                        app.demo.revision, local))

    try:
        frames(50)
        app.inputs.select()
        frames(20)
        print("EDIT viewport", app.check_viewport_fit(), "DPI", ui.Workspace.get_dpi_scale(),
              "NGX", carb.settings.get_settings().get("/ngx/enabled"), flush=True)
        # 16 moving objects. First target after capture can include a cold cache.
        for cycle in range(-2, 30):
            for target in ((180., 0., 0.), (190., 0., 0.), (210., 0., 0.), (215., 0., 0.)):
                t = time.perf_counter()
                app.inputs.coords.set_mm(target)
                app.preview_target()
                kit.update()
                record("preview_update", cycle, target, t)
            t = time.perf_counter()
            app._settle()
            record("release_details", cycle, target, t)
            kit.update()

        app.cancel()
        for cycle in range(-2, 30):
            target = (50., 50., 0.) if cycle % 2 == 0 else (0., 0., 0.)
            app.inputs.coords.set_mm(target)
            app.preview_target()
            app._settle()
            kit.update()
            if not app.commit_button.enabled:
                raise RuntimeError("benchmark expected a permitted translation")
            rev = app.demo.revision
            t = time.perf_counter()
            app.commit()
            kit.update()
            record("commit_update", cycle, target, t)
            if app.demo.revision != rev + 1 or app.reply.status != "ACCEPTED":
                raise RuntimeError("commit verification failed")
            np.testing.assert_allclose(app.demo.committed_xyz_mm(), target, rtol=0, atol=1e-9)
        with Path("edit.csv").open("x", encoding="utf-8", newline="") as file:
            out = csv.writer(file)
            out.writerow("phase cycle x_mm y_mm z_mm ms status pending revision local_MiB".split())
            out.writerows(samples)
        for phase in ("preview_update", "release_details", "commit_update"):
            group = [r for r in samples if r[0] == phase]
            q = np.percentile([r[5] for r in group], (50, 95, 99))
            print("EDIT", phase, len(group), "P50/P95/P99 ms", q.round(3), flush=True)
        print("EDIT pending", sum(r[7] for r in samples), "REVIEW", sum(r[6] == "REVIEW" for r in samples),
              "STALE", sum(r[6] == "STALE" for r in samples), "sampled peak MiB", max(r[9] for r in samples),
              flush=True)
        print("EDIT DONE", flush=True)
    finally:
        mem.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1] / "examples" / "interview" / "app.py"
    os.chdir(folder)
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), "--scenario", "move"]
    from app import create_app, kit
    try:
        run(create_app(), kit)
    except Exception:
        import traceback
        traceback.print_exc()
        print("EDIT FAILED", flush=True)
    finally:
        kit.close()
