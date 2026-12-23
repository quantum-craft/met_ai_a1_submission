"""Compare complete policy rows on the same L plant with and without GPU culling.

    python bench/bench_filter.py --out build/m5/filter.json

Requires a CUDA build and a compatible device. No fallback to a CPU-only
benchmark. Hardware acceleration applies to candidate rejection only.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from common import fc, machine
from fabclash import fab
from fabclash.detail import detail_rows
from verify_details import verify


def benchmark(reps):
    gpu = fc.Gpu()
    model = fab.make_fab(**fab.SIZES["L"])
    fab.inject_violations(model)
    scene = model.build()
    snapshot = fc.measurement_snapshot(scene, model=model, scene_id="injected",
                                       assembly_meshes=range(len(model.meshes)))
    reference = fc.plant_details(snapshot)
    verify(reference, model)
    expected = json.loads(json.dumps(reference["rows"], allow_nan=False))
    # No CPU rescan after the GPU call. Measure the actual returned policy
    # inventory. Keep remeasurement and serialization identical on both paths.
    modes = ("cpu", "gpu")
    times = {name: {"scan": [], "through_rows_json": []} for name in modes}
    evidence = {}
    first = {}
    for cycle in range(-4, reps):
        for name in (modes if cycle % 2 == 0 else modes[::-1]):
            start = perf_counter_ns()
            stats = scene.check_all() if name == "cpu" else scene.check_all_gpu(gpu)
            scanned = perf_counter_ns()
            payload = json.dumps(detail_rows(snapshot, fc.clash_table(scene)), allow_nan=False)
            end = perf_counter_ns()
            if json.loads(payload) != expected or stats["candidates"] != 23815:
                raise RuntimeError(f"{name} output mismatch")
            if name == "gpu":
                sent = stats["filter_near"] + stats["filter_unknown"]
                if stats["filter_clear"] + sent != stats["candidates"]:
                    raise RuntimeError("missing filter decisions")
                evidence = dict(cleared=stats["filter_clear"], cpu_recheck=sent)
            sample = dict(scan=(scanned-start)/1e6, through_rows_json=(end-start)/1e6)
            first.setdefault(name, sample)
            if cycle >= 0:
                for key, ms in sample.items():
                    times[name][key].append(ms)
    for mode in times.values():
        for key, samples in mode.items():
            mode[key] = dict(p50=float(np.median(samples)), p95=float(np.percentile(samples, 95)),
                             samples=samples)
    return dict(units="ms", warmup=4, reps=reps, first_ms=first, timings=times,
                gpu_last=evidence, policy_rows=len(reference["rows"]), candidates=stats["candidates"],
                machine=machine())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=30)
    args = p.parse_args()
    if args.reps < 1:
        p.error("reps must be positive")
    result = benchmark(args.reps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for mode, stats in result["timings"].items():
        for key, q in stats.items():
            print(mode, key, f"ms P50/P95 {q['p50']:.3f}/{q['p95']:.3f}")
