"""Run every benchmark and redraw the figures.

    python bench/run_all.py            # about 3 minutes
    python bench/run_all.py --quick    # without the 220k-object plant and the 16x-density plant

Results go to bench/results/*.json, figures to docs/fig/*.png.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    steps = [["bench_global.py"] + ([] if args.quick else ["--full"]), ["bench_drag.py"], ["drag_steps.py"], ["bench_sweep.py"], ["bench_pair.py"], ["plots.py"]]
    for cmd in steps:
        print(f"\n===== {' '.join(cmd)}", flush=True)
        t0 = time.perf_counter()
        subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]], check=True)
        print(f"===== {cmd[0]} finished in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
