"""Scenario 3: the plant-wide check.  How long does it take, how does it scale with the
size of the plant and the number of threads, and what does the GPU filter add?

    python bench/bench_global.py            # S, M, L, XL plants + the stress scene
    python bench/bench_global.py --full     # also XXL (220k objects) and L at 16x mesh density
"""
import argparse
import time

from common import clash_counts, clash_key, fc, gpu_state, machine, peak_rss_mb, repeat, rss_mb, save
from fabclash import fab

EXTRA = {"XXL": dict(nx=48, ny=25, floors=18, detail=4), "L16": dict(nx=20, ny=10, floors=12, detail=16)}
IDLE_S = 5.0  # this long without work and the GPU of the test machine is back at its idle clock


def warm_gpu(s, gpu, limit=10.0):
    """Keep the GPU busy until it runs at its working clock; returns the state its driver reports.

    A GPU that has had no work for a few seconds drops to an idle clock (a tenth of the working
    clock on the test machine), and short kernels launched now and then do not bring it back.
    A kernel time measured in that state describes the driver's power management more than
    the algorithm.  So every timed GPU run follows a burst of back-to-back double-precision
    filter launches, the reported clock is stored with the result, and the idle case is
    measured separately (gpu_from_idle).
    """
    t0 = time.perf_counter()
    while True:
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < 0.4:
            s.filter_flags_gpu(gpu, fc.Options(), fp64=True, filter_visits=0)
        state = gpu_state()
        spent = time.perf_counter() - t0
        if spent > limit or (state is None and spent > 2.0) or (state is not None and state["clock_mhz"] >= 0.6 * state["max_clock_mhz"]):
            return state


def gpu_row(runs, before, after):
    """Best and median total, the stages of the best run, the spread of the kernel time, the GPU clock around the runs."""
    runs = sorted(runs, key=lambda r: r["t_total"])
    st = runs[0]
    ks = sorted(r["t_kernel"] for r in runs)
    return dict(best=st["t_total"], median=runs[len(runs) // 2]["t_total"], broad=st["t_broad"], prepare=st["t_prepare"], filter=st["t_filter"],
                upload=st["t_upload"], kernel=st["t_kernel"], download=st["t_download"], narrow=st["t_narrow"], clear=st["filter_clear"],
                near=st["filter_near"], unknown=st["filter_unknown"], kernel_min=ks[0], kernel_median=ks[len(ks) // 2], kernel_max=ks[-1],
                clock_before=before, clock_after=after)


def measure(name, model, gpu, reps, thread_sweep=False):
    sm = model.summary()
    t0 = time.perf_counter()
    s = model.build()
    t_build = time.perf_counter() - t0
    row = dict(scene=name, objects=sm["objects"], assets=sm["assets"], asset_triangles=sm["asset_triangles"],
               world_triangles=sm["world_triangles"], t_build=t_build, tree_height=s.tree_height)
    nt = fc.hardware_threads()

    st1 = s.check_all(fc.Options(threads=1))
    ref = clash_key(s)
    row.update(candidates=st1["candidates"], touching=st1["touching"], violations=st1["clashes"], by_status=clash_counts(s),
               cpu1=dict(total=st1["t_total"], broad=st1["t_broad"], narrow=st1["t_narrow"], distance=st1["t_distance"],
                         penetration=st1["t_penetration"], containment=st1["t_inside"], visits=st1["visits"], tri_tests=st1["tri_tests"]))
    best, med, st = repeat(lambda: s.check_all(fc.Options()), reps)
    assert clash_key(s) == ref
    row["cpu"] = dict(threads=nt, best=best, median=med, broad=st["t_broad"], narrow=st["t_narrow"])
    best, med, st = repeat(lambda: s.check_all(fc.Options(any_hit=True)), reps)
    assert [k[:2] for k in clash_key(s)] == [k[:2] for k in ref], "any-hit found a different set of pairs"
    row["cpu_anyhit"] = dict(threads=nt, best=best, median=med)
    best, med, st = repeat(lambda: s.check_all_filtered(fc.Options()), reps)
    assert clash_key(s) == ref
    row["host_filter"] = dict(best=best, median=med, t_filter=st["t_filter"], clear=st["filter_clear"], near=st["filter_near"])
    st = s.check_all_filtered(fc.Options(threads=1))
    row["host_filter"]["t_filter_1thread"] = st["t_filter"]

    if gpu is not None:
        s.check_all_gpu(gpu, fc.Options())  # uploads the assets (float32 copy; the double copy follows on first use)
        row["gpu_asset_mb"] = gpu.mesh_bytes / 1e6
        for tag, kw in (("gpu", dict(filter_visits=512)), ("gpu_unlimited", dict(filter_visits=0)), ("gpu_fp64", dict(filter_visits=512, fp64=True))):
            before = warm_gpu(s, gpu)
            runs = [s.check_all_gpu(gpu, fc.Options(), **kw) for _ in range(reps)]
            after = gpu_state()
            assert clash_key(s) == ref, tag
            row[tag] = gpu_row(runs, before, after)
        # the same check on a GPU that was left alone for a few seconds, as it is when a check is run now and then
        time.sleep(IDLE_S)
        before = gpu_state()
        runs = [s.check_all_gpu(gpu, fc.Options(), filter_visits=512) for _ in range(3)]
        after = gpu_state()
        assert clash_key(s) == ref, "gpu_from_idle"
        row["gpu_from_idle"] = gpu_row(runs, before, after)

    if thread_sweep:
        row["thread_sweep"] = []
        for t in [x for x in (1, 2, 4, 8, 16, 24, 32) if x <= nt]:
            best, med, st = repeat(lambda: s.check_all(fc.Options(threads=t)), 1 if t == 1 else reps)
            row["thread_sweep"].append(dict(threads=t, best=best, broad=st["t_broad"], narrow=st["t_narrow"]))
    row["rss_mb"] = rss_mb()
    # the peak of the whole process so far: it includes the Python generator and the scenes measured before this one
    row["peak_rss_mb"] = peak_rss_mb()
    g, gi = row.get("gpu"), row.get("gpu_from_idle")
    print(f"{name:>12}: {row['objects']:>7} objects {row['world_triangles'] / 1e6:7.1f}M tris | {row['candidates']:>7} pairs, "
          f"{row['violations']:>6} violations | 1 thread {row['cpu1']['total']:.3f}s, {nt} threads {row['cpu']['best']:.4f}s, "
          f"any-hit {row['cpu_anyhit']['best']:.4f}s"
          + (f", GPU filter {g['best']:.4f}s (kernel {g['kernel_median'] * 1e3:.2f} ms), from an idle GPU {gi['best']:.4f}s "
             f"(kernel {gi['kernel_median'] * 1e3:.2f} ms)" if g else ""), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also the XXL plant and the 16x-density L plant")
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()
    gpu = None
    if fc.has_cuda:
        try:
            gpu = fc.Gpu()
        except RuntimeError:
            gpu = None
    rows = []
    names = ["S", "M", "L", "XL"] + (["XXL", "L16"] if args.full else [])
    for name in names:
        cfg = dict(fab.SIZES.get(name) or EXTRA[name])
        t0 = time.perf_counter()
        model = fab.make_fab(**cfg)
        t_gen = time.perf_counter() - t0
        for frac in (0.0, 0.15):
            m = model.copy()
            if frac:
                fab.perturb(m, frac)
            row = measure(f"{name}{' dirty' if frac else ''}", m, gpu, args.reps, thread_sweep=(name in ("L", "XL") and frac > 0))
            row.update(size=name, displaced_fraction=frac, t_generate=t_gen, config=cfg)
            if frac and "gpu_asset_mb" in row:
                row["gpu_asset_mb"] = rows[-1]["gpu_asset_mb"]  # the same assets as the clean variant: the size of the float32 copy
            rows.append(row)
    soup = fab.make_soup(20000, 4.0, 4.0)
    row = measure("soup", soup, gpu, args.reps, thread_sweep=True)
    row.update(size="soup", displaced_fraction=None, config=dict(n=20000, spacing=4.0, detail=4.0))
    rows.append(row)
    save("global", dict(machine=machine(), rows=rows))


if __name__ == "__main__":
    main()
