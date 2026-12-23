"""Endpoint replacement on a fixed L plant, with two identical output contracts.

    python bench/bench_layout.py --out build/m5/layout.json --reps 20

Both native paths receive the same expanded absolute poses and return a sorted
policy table. The public move API updates pairs as it places objects, including
on the fresh fork. The full path then discards that result via check_all.
This compares two available workflows, not an optimal bulk rebuild. No sweep,
commit, material intersection or GUI work is included.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from common import fc, machine, peak_rss_mb
from fabclash import fab


WARMUP = 3
SHIFTS = (0.180, 0.215)


def _summary(values):
    p50, p95, p99 = np.percentile(values, (50, 95, 99))
    return dict(p50=float(p50), p95=float(p95), p99=float(p99), samples=values)


def _step(base, work, ids, poses, opts):
    # Passing None requests a new copy of the same committed plant.
    full = work is None
    start = perf_counter_ns()
    if full:
        work = base.fork()
    placed = perf_counter_ns()
    work.move(ids, poses, opts, rigid_group=False)
    moved = perf_counter_ns()
    if full:
        work.check_all(opts)
    checked = perf_counter_ns()
    rows = fc.clash_table(work)
    end = perf_counter_ns()
    phases = dict(total=end-start, move=moved-placed, rows=end-checked)
    if full:
        phases.update(fork=placed-start, scan=checked-moved)
    return work, rows, phases


def _verify(result, ids, poses):
    # Equal distances can have different witnesses. Compare the full policy
    # identity and status, plus actual target poses even for clean objects.
    scene, rows, _ = result
    for i, goal in zip(ids, poses):
        if not np.array_equal(scene.transform(int(i)), goal):
            raise RuntimeError(f"wrong pose for instance {i}")
    return sorted((r["a"], r["b"], r["status"]) for r in rows)


def compare(base, ids, reps, warmup=WARMUP):
    """base must be a protected scene with its policy scan already populated."""
    if not len(ids) or reps < 1 or warmup < 0:
        raise ValueError("expected a selection, positive reps and nonnegative warmup")
    opts = fc.Options(use_cache=False, any_hit=False, classify=True)
    ids = np.asarray(ids, dtype=np.uint32)
    if len(set(ids)) != len(ids) or any(base.group_of(int(i)) for i in ids):
        raise ValueError("choose unique ungrouped instances")
    home = np.stack([base.transform(int(i)) for i in ids])
    proposals = []
    for shift in SHIFTS:
        goal = home.copy()
        goal[:, 0, 3] += shift
        proposals.append(goal)

    # The reusable path needs its own initialized copy once per selection.
    # Report that preparation separately from steady-state move and output.
    samples = defaultdict(list)
    references = {}
    for k in range(-warmup, reps):
        first = k % 2
        t0 = perf_counter_ns()
        work = base.fork()
        work.check_all(opts)
        initial = fc.clash_table(work)
        t1 = perf_counter_ns()
        if k >= 0:
            samples["prepare"].append((t1-t0) / 1e6)

        for index, phase in ((first, "first"), (1-first, "reuse")):
            goal = proposals[index]
            # Alternate which path runs first without tying order to direction.
            order = ("incremental", "full") if (k // 2) % 2 else ("full", "incremental")
            results = {}
            for path in order:
                result = _step(base, work if path == "incremental" else None, ids, goal, opts)
                results[path] = result
                if k >= 0:
                    for label, ns in result[2].items():
                        samples[f"{phase}_{path}_{label}"].append(ns / 1e6)
                    if phase == "first" and path == "incremental":
                        samples["first_including_prepare"].append((t1-t0+result[2]["total"]) / 1e6)
            for path, result in results.items():
                states = _verify(result, ids, goal)
                if states != references.setdefault(index, states):
                    raise RuntimeError(f"policy mismatch at {SHIFTS[index]} m for {path}")
            del results, result
    for i, original in zip(ids, home):
        if not np.array_equal(base.transform(int(i)), original):
            raise RuntimeError("committed scene changed")
    return dict(moved=len(ids), ids=ids.tolist(), before=len(initial),
                endpoints=[dict(x_m=shift, violations=len(references[j]),
                                unresolved=sum(status == "unknown" for _, _, status in references[j]))
                           for j, shift in enumerate(SHIFTS)],
                timings={name: _summary(times) for name, times in samples.items()})


def benchmark(reps):
    start = perf_counter_ns()
    model = fab.make_fab(**fab.SIZES["L"])
    built = perf_counter_ns()
    editor = fc.Editor(model.build(), strict_assets=False)
    ready = perf_counter_ns()
    snapshot = fc.measurement_snapshot(editor, model=model, scene_id="layout",
                                       assembly_meshes=range(len(model.meshes)))
    captured = perf_counter_ns()
    base = snapshot._scene.fork()
    base.check_all(fc.Options(use_cache=False, any_hit=False, classify=True))
    scanned = perf_counter_ns()
    # Time the actual application-layer fork and initial inventory too.
    init = []
    for k in range(-WARMUP, reps):
        t = perf_counter_ns()
        trial = fc.LayoutTrial(snapshot, editor=editor, motion=True)
        elapsed = (perf_counter_ns() - t) / 1e6
        if k >= 0:
            init.append(elapsed)
        del trial
    eligible = [i for i, tag in enumerate(model.tag) if tag == "hookup" and not model.group[i]]
    if len(eligible) < 1000:
        raise RuntimeError("L plant needs at least 1000 ungrouped hookups")
    selection = np.random.default_rng(0).permutation(eligible)
    cases = []
    for count in (1, 16, 100, 1000):
        case = compare(base, selection[:count], reps)
        # 40 mm radius pipes pass through 500 mm square openings, 25 mm
        # clearance required. At +180 mm the remaining gap is 30 mm.
        # At +215 mm each selected pipe intersects its slab.
        if case["before"] or [(e["violations"], e["unresolved"]) for e in case["endpoints"]] != [
                (0, 0), (count, 0)]:
            raise RuntimeError("unexpected pipe/slab workload")
        cases.append(case)
        print(count, "moves, ms P50/P95/P99", flush=True)
        for key in ("prepare", "first_including_prepare", "first_full_total",
                    "reuse_incremental_total", "reuse_full_total", "reuse_full_scan"):
            q = case["timings"][key]
            print(key, *(round(q[p], 3) for p in ("p50", "p95", "p99")), flush=True)
    setup = dict(generate=(built-start)/1e6, build_editor=(ready-built)/1e6,
                 capture=(captured-ready)/1e6, initial_scan=(scanned-captured)/1e6)
    return dict(units="ms", plant_objects=len(model), selection="ungrouped hookups, seed 0",
                warmup=WARMUP, reps=reps, setup_once=setup, layout_trial_init=_summary(init),
                cases=cases, process_peak_mb=peak_rss_mb(), machine=machine())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, default=20)
    args = p.parse_args()
    if args.reps < 1:
        p.error("--reps must be positive")
    report = benchmark(args.reps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
