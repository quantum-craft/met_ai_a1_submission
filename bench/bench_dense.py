"""CPU density stress test with analytical pair, location and volume checks.

    python bench/bench_dense.py --reps 10 --out build/m5/dense.json

Each row uses the same 12-triangle unit cube. Only the translations change.
Times exclude validation and file I/O. Scan and export are separate calls.
The 256-object comparison is explicitly scan-only, never a truncated export.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

if __package__:
    from .common import fc, machine, peak_rss_mb
else:
    from common import fc, machine, peak_rss_mb
from fabclash import shapes as sh


SEED = 2026


def layout(n, moved, seed):
    """Grid centres start at (2, 2, 2) m. Move a subset into [-.25, .25)^3.

    A pair overlaps iff both IDs moved. Distinct coordinates on every axis
    avoid coincident faces. Binary fractions make all input offsets exact.
    """
    if not 0 <= moved <= min(n, 512) or n < 2:
        raise ValueError("expected at least two objects and up to 512 moved IDs")
    width = int(np.ceil(np.cbrt(n)))
    centres = 2. * (1 + np.stack(np.unravel_index(np.arange(n), (width,) * 3), axis=1))
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(n, moved, replace=False))
    for axis in range(3):
        centres[ids, axis] = (rng.choice(512, moved, replace=False) - 256) / 1024
    return centres, set(combinations(ids.tolist(), 2))


def build(centres):
    scene = fc.Scene()
    mesh = scene.add_mesh(fc.Mesh(*sh.box()))
    scene.set_rule(1, 1, 0., fc.Policy.CHECK)
    for centre in centres:
        scene.add_instance(mesh, sh.xform(centre), 1)
    return scene


def verify(report, centres, expected):
    """Check the actual JSON output against the input, without mesh queries."""
    rows = report["rows"]
    if (len(rows) != len(expected) or {(r["a"], r["b"]) for r in rows} != expected
            or report["pending_count"] or not report["complete"]
            or report["positive_count"] != len(expected)):
        raise RuntimeError("incomplete or unexpected pair set")
    worst = 0.
    for r in rows:
        a, b = r["a"], r["b"]
        lo = np.maximum(centres[a], centres[b]) - .5
        hi = np.minimum(centres[a], centres[b]) + .5
        if (not r["complete"] or r["verdict"] != "BLOCKED" or r["point_kind"] != "interior"
                or not np.all(lo < r["point_m"]) or not np.all(r["point_m"] < hi)):
            raise RuntimeError(f"invalid interior location for {a}, {b}")
        error = abs(float(np.prod(hi - lo)) - r["overlap_m3"])
        if not error <= 1e-12:
            raise RuntimeError(f"invalid volume for {a}, {b}")
        worst = max(worst, error)
    return dict(positive_count=report["positive_count"], pending=report["pending_count"],
                pending_fraction=report["pending_count"] / len(rows) if rows else None,
                max_volume_error_m3=worst if rows else None)


def summarize(values):
    return dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)), samples=values)


def run_case(n, moved, *, reps, seed=SEED, details=True):
    if reps < 1:
        raise ValueError("reps must be positive")
    centres, expected = layout(n, moved, seed)
    start = perf_counter_ns()
    scene = build(centres)
    built = perf_counter_ns()
    snapshot = fc.measurement_snapshot(scene) if details else None
    setup = dict(build_ms=(built - start) / 1e6,
                 snapshot_ms=(perf_counter_ns() - built) / 1e6 if details else None)
    warm = {}
    times = {}
    evidence = None
    for k in range(-1, reps):
        begin = perf_counter_ns()
        stats = scene.check_all()
        elapsed = (perf_counter_ns() - begin) / 1e6
        samples = dict(scan=elapsed, broad=stats["t_broad"] * 1e3, narrow=stats["t_narrow"] * 1e3)
        hits = scene.clashes()
        if (any(stats[key] != len(expected) for key in ("candidates", "evaluated", "clashes"))
                or set(zip(hits["a"].tolist(), hits["b"].tolist())) != expected):
            raise RuntimeError("native scan disagrees with analytical cube pairs")
        if details:
            # One independent scan feeds the entire export. The two cumulative
            # timings share the same starting instant. Do not add them.
            begin = perf_counter_ns()
            report = fc.plant_details(snapshot)
            measured = perf_counter_ns()
            payload = json.dumps(report, allow_nan=False)
            done = perf_counter_ns()
            samples.update(scan_and_details=(measured - begin) / 1e6,
                           serialize=(done - measured) / 1e6, scan_to_json=(done - begin) / 1e6)
            del report
            evidence = verify(json.loads(payload), centres, expected)
            evidence["json_bytes"] = len(payload)  # json.dumps defaults to ASCII
            del payload
        if k == -1:
            warm = samples
        else:
            for key, value in samples.items():
                times.setdefault(key, []).append(value)
    return dict(objects=n, moved=moved, moved_fraction=moved / n, possible_pairs=n * (n - 1) // 2,
                expected_pairs=len(expected), candidates=stats["candidates"], evaluated=stats["evaluated"],
                violations=stats["clashes"], tri_tests=stats["tri_tests"], tree_height=scene.tree_height,
                scope="full" if details else "scan_only", evidence=evidence, setup=setup,
                first_ms=warm, timings_ms={key: summarize(values) for key, values in times.items()},
                process_peak_so_far_mb=peak_rss_mb())


def benchmark(reps):
    rows = []
    for n, cluster in ((16, 16), (64, 64), (256, 256), (10_000, 100)):
        for moved in (0, cluster):
            row = run_case(n, moved, reps=reps, details=n != 256)
            rows.append(row)
            print(f"objects={n} moved={moved} violations={row['violations']} {row['scope']}", flush=True)
            for key, stat in row["timings_ms"].items():
                print(f"  {key} P50/P95 {stat['p50']:.3f}/{stat['p95']:.3f} ms", flush=True)
    return dict(seed=SEED, backend="CPU", warmup=1, reps=reps, numpy=np.__version__,
                geometry="1 m cube, 12 triangles, 2 m grid pitch, 0.5 m cluster width",
                rows=rows, machine=machine())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("reps must be positive")
    result = benchmark(args.reps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
