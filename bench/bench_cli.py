"""Time the actual CLI from process launch to receiving all JSON bytes.

    python bench/bench_cli.py --reps 3 --out build/m5/cli.json

Each call starts a new Python process. This is not a cold disk cache, a GUI
measurement, or a subprocess memory benchmark. Validation is outside the timer.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

if __package__:
    from .common import ROOT, machine
else:
    from common import ROOT, machine


CASES = ("precision", "drag", "layout", "columns", "clean_details", "details", "structure", "audit")


def check(name, data):
    if not data["complete"] or data.get("pending_count", 0):
        raise RuntimeError(f"incomplete {name} response")
    rows = data.get("rows", [])
    if name == "precision":
        ok = [(r["input_um"], r["verdict"]) for r in rows] == [
            (24999, "BLOCKED"), (25000, "CLEAR"), (25001, "CLEAR")]
    elif name == "drag":
        ok = (data["original_unchanged"] and data["moved_count"] == 16
              and [(f["offset_mm"], f["path"]["status"], len(f["rows"])) for f in data["frames"]]
              == [(x, "CLEAR" if x == 180 else "BLOCKED", 0 if x in (180, 1000) else 14)
                  for x in (180, 190, 210, 215, 1000, 215, 180)])
    elif name == "layout":
        ok = (data["original_unchanged"] and not data["path_checked"]
              and data["original_count"] == 12 and len(data["batch"]["rows"]) == 9)
    elif name == "columns":
        ok = len(rows) == 334 and data["cross_floor"] == 134
    elif name in ("details", "clean_details"):
        ok = (data["coverage"] == "reported_policy_pairs"
              and (len(rows), data["positive_count"]) == ((12, 8) if name == "details" else (0, 0)))
    elif name in ("structure", "audit"):
        scope = "positive_solid_volume" if name == "audit" else "reported_policy_pairs"
        ok = (data["coverage"] == scope and len(rows) == 1
              and (rows[0]["a"], rows[0]["b"]) == (11496, 13692)
              and len(rows[0]["regions"]) == 3 and abs(rows[0]["overlap_m3"] - .880658584) < 1e-9)
    else:
        raise ValueError(name)
    if not ok:
        raise RuntimeError(f"unexpected {name} response")


def benchmark(reps):
    results = {name: dict(samples_ms=[], json_bytes=[]) for name in CASES}
    for cycle in range(reps):
        for name in CASES[cycle % len(CASES):] + CASES[:cycle % len(CASES)]:
            cmd = [sys.executable, "-B", "examples/interview/console.py", name, "--json"]
            start = perf_counter_ns()
            payload = subprocess.check_output(cmd, cwd=ROOT)
            ms = (perf_counter_ns() - start) / 1e6
            check(name, json.loads(payload))
            results[name]["samples_ms"].append(ms)
            results[name]["json_bytes"].append(len(payload))
            print(name, round(ms, 3), "ms", flush=True)
    for result in results.values():
        result["median_ms"] = float(np.median(result["samples_ms"]))
    return dict(reps=reps, warmup=0, cases=results, machine=machine())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("reps must be positive")
    report = benchmark(args.reps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
