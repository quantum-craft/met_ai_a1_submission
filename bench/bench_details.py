"""Time policy scans, complete policy-row measurements, and a recorded drag.

From the repository root: python bench/bench_details.py --out build/m2/details-ms.json
No viewport or disk I/O in the timed sections. Each distribution is timed
separately; the full export measurements include the scan, details and JSON.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from common import ROOT, fc, machine, peak_rss_mb
from fabclash.detail import detail_rows
from verify_details import STAIRS, check_overlap, triangles, verify

sys.path.insert(0, str(ROOT / "examples" / "interview"))
from controller import Demo  # noqa: E402
from motion import Motion  # noqa: E402


def benchmark(reps):
    demo = Demo("L")
    injected = demo.open("injected")
    model = injected.model
    args = dict(model=model, scene_id="injected", assembly_meshes=range(len(model.meshes)))
    t0 = perf_counter_ns()
    sn = fc.measurement_snapshot(injected.editor, **args)
    t1 = perf_counter_ns()
    initial = fc.plant_details(sn)
    t2 = perf_counter_ns()
    verify(initial, model)
    scene = sn._scene.fork()
    scene.check_all()
    raw = fc.clash_table(scene)
    sc = demo.open("move")
    drag = fc.measurement_snapshot(sc.editor, model=sc.model, scene_id="move",
                                   assembly_meshes=range(len(sc.model.meshes)))
    init = perf_counter_ns()
    trial = fc.LayoutTrial(drag, editor=sc.editor, motion=True)
    trial_ms = (perf_counter_ns() - init) / 1e6
    motion = Motion(demo, drag)
    bodies = [triangles(model, i) for i in STAIRS]
    start, end = demo.targets(180), demo.targets(215)
    times = {}

    def timed(key, call):
        t = perf_counter_ns()
        result = call()
        if k >= 0:
            times.setdefault(key, []).append((perf_counter_ns() - t) / 1e6)
        return result

    def export(scope):
        return json.dumps(fc.plant_details(sn, scope=scope), allow_nan=False)

    for k in range(-3, reps):
        scan = timed("native_scan", scene.check_all)
        details = timed("existing_12_rows", lambda: detail_rows(sn, raw))
        full = timed("all_policy_json", lambda: export("all"))
        scoped = timed("equipment_policy_json", lambda: export("equipment_structure"))
        audit = timed("equipment_audit_json", lambda: json.dumps(
            fc.audit_volumes(sn, scope="equipment_structure"), allow_nan=False))
        columns = timed("columns_3m", lambda: fc.measure_columns(drag, 3.))
        trial.update(start)
        target = timed("drag_target", lambda: trial.update(end))
        path = timed("drag_path", lambda: sc.editor.preview(drag.revision, end))

        def settle():
            pose, rows = trial.settle(target["target_id"])
            return detail_rows(pose, rows, scope="drag")

        measured = timed("drag_settle", settle)
        # Also time the actual controller path, not a sum of percentile estimates.
        motion.preview(180)
        reply, frame = timed("motion_preview", lambda: motion.preview(215))
        _, final = timed("motion_release", lambda: motion.settle(frame["target_id"]))
        for payload in (scoped, audit):
            role = json.loads(payload)
            if (not role["complete"] or role["pending_count"] or len(role["rows"]) != 1
                    or (role["rows"][0]["a"], role["rows"][0]["b"]) != STAIRS):
                raise RuntimeError("wrong equipment-to-building result")
            check_overlap(role["rows"][0], STAIRS, bodies)
        if (not columns["complete"] or len(columns["rows"]) != 334 or columns["cross_floor"] != 134
                or reply.status != "BLOCKED" or len(final) != 14
                or any(r["target_id"] != frame["target_id"] for r in final)
                or any(r["target_id"] != target["target_id"] for r in measured)
                or [dict(r, target_id=target["target_id"]) for r in final] != measured):
            raise RuntimeError("column report or end-to-end motion changed")
        if (scan["clashes"] != 12 or len(details) != 12 or not all(r["complete"] for r in details)
                or target["after_count"] != 14
                or path["status"] != "BLOCKED" or len(measured) != 14
                or any(not r["complete"] or not r["overlap_m3"] for r in measured)):
            raise RuntimeError("benchmarked work changed")
        verify(json.loads(full), model)
    stats = {key: dict(p50=float(np.median(t)), p95=float(np.percentile(t, 95)),
                       p99=float(np.percentile(t, 99)), samples=t)
             for key, t in times.items()}
    return dict(capture_ms=(t1-t0)/1e6, first_details_ms=(t2-t1)/1e6,
                trial_init_ms=trial_ms, column_candidates=columns["candidates"],
                column_pairs=columns["possible_pairs"], audit_candidates=role["candidates"],
                warmup=3, reps=reps, plant_objects=sn._scene.num_instances,
                units="ms", timings=stats, peak_working_set_mb=peak_rss_mb(), machine=machine())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("reps must be positive")
    report = benchmark(args.reps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    for key, t in report["timings"].items():
        print(f"{key} P50/P95 {t['p50']:.3f}/{t['p95']:.3f} ms")
