"""Which steps of a drag are the slow ones?

bench_drag.py reports percentiles.  This script takes one path from it, the tool dragged
with its work area and hook-up lines in 5 mm steps, and looks at the individual steps:
how long a step takes when the scene has no violation, and where along the path the slow
steps are.  The time of a step is the minimum over a few repeats of the whole path, so a
one-off hiccup of the machine does not show up as a slow step.

    python bench/drag_steps.py [--size L]
"""
import argparse

import numpy as np

from bench_drag import scenarios
from common import clash_key, fc, machine, save
from fabclash import fab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="L")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    m = fab.make_fab(**fab.SIZES[args.size])
    sc = scenarios(m, np.random.default_rng(5))
    name = next(k for k in sc if k.startswith("tool"))
    ids, steps, rigid = sc[name]
    base = np.stack([m.xf[i] for i in ids])
    path = np.stack([np.einsum("ij,njk->nik", D, base) for D in steps])
    shift = np.linalg.norm(path[:, 0, :3, 3] - base[0, :3, 3], axis=1)  # how far the tool is from where it started

    us = None
    for _ in range(args.repeats):
        s = m.build()
        s.check_all(fc.Options())
        r = s.drag(np.array(ids, dtype=np.uint32), path, fc.Options(), rigid)
        inc = clash_key(s)
        s.check_all(fc.Options())
        assert inc == clash_key(s), "incremental result differs from the from-scratch check"
        t = np.asarray(r["seconds"]) * 1e6
        us = t if us is None else np.minimum(us, t)
    ev, sk, tot = (np.asarray(r[k]) for k in ("evaluated", "skipped", "total_clashes"))

    srt = np.sort(us)
    print(f"plant {args.size}, {name}: {len(ids)} objects, {len(us)} steps, per-step minimum over {args.repeats} repeats")
    print(f"  median {np.median(us):.1f} us, p99 {srt[int(0.99 * len(us))]:.1f} us, max {us.max():.1f} us")
    buckets = []
    for lo, hi in ((0, 50), (50, 200), (200, 500), (500, None)):
        k = (us >= lo) & (us < (hi if hi is not None else np.inf))
        if not k.any():
            continue
        b = dict(from_us=lo, to_us=hi, steps=int(k.sum()), pairs_evaluated_mean=float(ev[k].mean()), pairs_skipped_mean=float(sk[k].mean()),
                 violations_min=int(tot[k].min()), violations_max=int(tot[k].max()))
        buckets.append(b)
        print(f"  {lo:>4} to {str(hi) if hi is not None else 'more':>4} us: {b['steps']:4d} steps | pairs evaluated {b['pairs_evaluated_mean']:5.1f}, "
              f"skipped by the cache {b['pairs_skipped_mean']:4.1f} | violations in the scene {b['violations_min']} to {b['violations_max']}")
    quiet = tot == 0
    print(f"  steps with no violation in the scene: {int(quiet.sum())}, median {np.median(us[quiet]):.1f} us, slowest {us[quiet].max():.1f} us")
    slow = np.flatnonzero(us >= 500)
    print(f"  the {len(slow)} steps of 500 us or more (distance of the tool from its start, time, pairs evaluated, violations):")
    rows = []
    for i in slow:
        rows.append(dict(step=int(i), shift_m=float(shift[i]), us=float(us[i]), pairs_evaluated=int(ev[i]), violations=int(tot[i])))
        print(f"     step {i:3d}: {shift[i]:.3f} m  {us[i]:7.1f} us  {ev[i]:2d} pairs  {tot[i]:2d} violations")
    save("drag_steps", dict(machine=machine(), plant=args.size, scenario=name, objects_moved=len(ids), steps=int(len(us)), repeats=args.repeats,
                            p50_us=float(np.median(us)), p99_us=float(srt[int(0.99 * len(us))]), max_us=float(us.max()), buckets=buckets,
                            quiet_steps=int(quiet.sum()), quiet_median_us=float(np.median(us[quiet])), quiet_max_us=float(us[quiet].max()),
                            slow_steps=rows))


if __name__ == "__main__":
    main()
