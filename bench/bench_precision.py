"""Time a 25 mm clearance check on parallel faces with a known analytical gap.

    python bench/bench_precision.py --out build/m1/precision.json

The two instances share one box mesh. Each round captures a fresh snapshot,
queries it twice and rotates the three kernel calls. "first" is the first
query on a new snapshot in a warm process. Validation and I/O are not timed.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from common import fc, machine
from fabclash import shapes


REQUIRED = 0.025
TOL = 1e-9
WARMUP = 3


def make_scene(mesh, xa, xb):
    scene = fc.Scene()
    asset = scene.add_mesh(mesh)
    scene.add_instance(asset, xa)
    scene.add_instance(asset, xb)
    scene.set_rule(0, 0, REQUIRED)
    return scene


def validate(method, result, gap, triangles):
    """Return comparable evidence. Brute force has no independent lower bound."""
    if method in ("first", "reuse"):
        expected = "BLOCKED" if gap < REQUIRED else "CLEAR"
        lo, hi = result["lower_m"], result["upper_m"]
        if (not result["complete"] or result["verdict"] != expected
                or not lo <= gap <= hi or hi - lo > TOL
                or result["at_design_boundary"] != (gap == REQUIRED)):
            raise ValueError((method, gap, result))
        measured = result["surface_gap_m"]
        width = hi - lo
    else:
        measured = math.dist(result["pa"], result["pb"])
        if result["incomplete"] or not result["within"] or not result["lower"] <= gap + 1e-12:
            raise ValueError((method, gap, result))
        # Raw witness minus lower bound, before the API's numerical guards.
        width = None if method == "brute" else measured - result["lower"]
        if width is not None and not -1e-12 <= width <= TOL:
            raise ValueError(("witness interval outside tolerance", method, width))
    if not abs(measured - gap) <= 1e-12:
        raise ValueError((method, gap, measured))
    return dict(gap_m=measured, abs_error_m=abs(measured - gap), width_m=width,
                verdict=result.get("verdict"), margin_m=result.get("margin_m"),
                visits=result["visits"] if method != "brute" else None,
                tri_tests=result["tri_tests"] if method != "brute" else triangles ** 2)


def benchmark(subdiv, gap_um, reps):
    geometry = shapes.box(subdiv=subdiv)
    gap = gap_um / 1e6
    xa, xb = np.eye(4), shapes.xform((1 + gap, 0, 0))
    times, evidence = {}, {}

    def timed(name, call):
        start = perf_counter_ns()
        result = call()
        elapsed_us = (perf_counter_ns() - start) / 1000
        if i >= WARMUP:
            times.setdefault(name, []).append(elapsed_us)
        return result

    for i in range(WARMUP + reps):
        mesh = timed("mesh", lambda: fc.Mesh(*geometry))
        scene = timed("scene", lambda: make_scene(mesh, xa, xb))
        snapshot = timed("snapshot", lambda: fc.measurement_snapshot(scene))

        def query():
            return fc.measure_clearance(snapshot, 0, 1, abs_tol_m=TOL)

        results = dict(first=timed("first", query), reuse=timed("reuse", query))

        pair = (mesh, xa, mesh, xb)
        kernels = [
            ("brute", lambda: fc.pair_distance_brute(*pair)),
            ("strict", lambda: fc.pair_distance(*pair, certify=True, stop=0, tie=0, decide=REQUIRED - TOL)),
            ("tie", lambda: fc.pair_distance(*pair, certify=True, stop=0, tie=TOL, decide=REQUIRED - TOL)),
        ]
        shift = i % len(kernels)
        for name, call in kernels[shift:] + kernels[:shift]:
            results[name] = timed(name, call)
        for name, result in results.items():
            record = validate(name, result, gap, mesh.num_tris)
            if record != evidence.setdefault(name, record):
                raise ValueError(f"Unstable measurement for {name}, gap {gap_um} um")

    phases = {}
    for name, samples in times.items():
        p50, p95 = np.percentile(samples, [50, 95])
        phases[name] = dict(p50_us=float(p50), p95_us=float(p95), samples_us=samples,
                            **evidence.get(name, {}))
    print(f"{mesh.num_tris:3} faces, {gap_um} um  " + "  ".join(
        f"{k} {r['p50_us']:.2f}/{r['p95_us']:.2f}" for k, r in phases.items()))
    return dict(subdiv=subdiv, faces_per_mesh=mesh.num_tris, reference_um=gap_um, phases=phases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    details = machine()
    print("P50/P95 in microseconds")
    rows = [benchmark(n, um, args.reps) for n in (1, 4) for um in (24999, 25000, 25001)]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = dict(machine=details, reps=args.reps, warmup=WARMUP, required_m=REQUIRED,
                      abs_tol_m=TOL, tie_m=TOL, decide_m=REQUIRED - TOL, cases=rows)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
