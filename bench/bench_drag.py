"""Scenario 1: the editor.  Objects are dragged in small steps at a high rate; every step
must leave the violation set exactly as a from-scratch check would compute it.

Measured per step, natively (Scene.drag runs the whole path in C++): latency, how many
neighbour pairs had to be evaluated and how many the motion-bound cache proved unchanged.
After each path the incremental result is compared with a from-scratch check.

    python bench/bench_drag.py [--size L]
"""
import argparse

import numpy as np

from common import clash_key, fc, machine, save
from fabclash import fab, shapes

MODES = {
    "exact": dict(),
    "exact, no cache": dict(use_cache=False),
    "fast (any-hit)": dict(any_hit=True),
    "exact, 1 thread": dict(threads=1),
}


def T(dx=0.0, dy=0.0, dz=0.0, yaw=0.0, about=None):
    """World-frame displacement: optional yaw about a vertical axis through `about`, then a shift."""
    M = shapes.rot_z(yaw)
    if about is not None:
        c = np.asarray(about, dtype=float)
        M[:3, 3] = c - M[:3, :3] @ c
    M[:3, 3] += (dx, dy, dz)
    return M


def scenarios(m, rng):
    """name -> (ids, list of world-frame displacements D_k, rigid_group)."""
    out = {}
    clean = [L for L in m.lots if L["kind"] == "cleanroom"]
    ramp = np.concatenate([np.linspace(0, 2.0, 401)[1:], np.linspace(2.0, 0, 401)[1:]])  # 5 mm steps, there and back

    for label, content in (("tool with its work area and hook-up lines", "tool"), ("precision instrument (6 to 12 m keep-out distances)", "precision")):
        lots = [L for L in clean if L["content"] == content and not L.get("rotated")]
        if lots:
            t = lots[len(lots) // 2]["tools"][0]
            ids = [t["id"], t["access"], *t["hookups"]]
            out[label] = (ids, [T(dx=x) for x in ramp], True)

    aisles = [L for L in clean if L.get("carts")]
    if aisles:
        L = aisles[len(aisles) // 2]
        cart = L["carts"][0]
        c = m.xf[cart][:3, 3]
        steps = [T(dx=0.01 * k, yaw=0.002 * k, about=c) for k in range(1, 1501)]  # 15 m along the aisle, turning slowly
        out["cart pushed 15 m along an aisle"] = ([cart], steps, False)

    lift = m.meta["lifts"][0]
    zs = np.arange(lift["z_min"], lift["z_max"], 0.02)[1:]
    out["lift car travelling the whole shaft"] = ([lift["car"]], [T(dz=z - lift["z_min"]) for z in zs], False)

    crates = [c for L in m.lots for c in L.get("crates", [])]
    if crates:
        pick = rng.choice(crates, size=min(1000, len(crates)), replace=False)
        nx, ny = m.meta["nx"], m.meta["ny"]
        jumps = []
        for c in pick:
            f = m.floor[c]
            jumps.append(([int(c)], shapes.yaw4(0, (rng.uniform(2, nx * fab.G - 2), rng.uniform(fab.G + 2, ny * fab.G - 2), f * fab.H))))
        out["1000 crates teleported to random places (no coherence)"] = jumps  # absolute placements, one object each
    return out


def run(m, name, spec, mode, opts_kw):
    s = m.build()
    s.check_all(fc.Options())
    o = fc.Options(**opts_kw)
    if isinstance(spec, list):  # independent absolute placements
        sec, ev, sk = [], [], []
        for ids, X in spec:
            r = s.drag(np.array(ids, dtype=np.uint32), X[None, None], o, False)
            sec.append(r["seconds"][0]); ev.append(r["evaluated"][0]); sk.append(r["skipped"][0])
        sec, ev, sk = np.array(sec), np.array(ev), np.array(sk)
        totals = np.array([s.num_clashes])
        n_ids = 1
    else:
        ids, steps, rigid = spec
        base = np.stack([m.xf[i] for i in ids])
        path = np.stack([np.einsum("ij,njk->nik", D, base) for D in steps])
        r = s.drag(np.array(ids, dtype=np.uint32), path, o, rigid)
        sec, ev, sk, totals = r["seconds"], r["evaluated"], r["skipped"], r["total_clashes"]
        n_ids = len(ids)
    inc = clash_key(s)
    s.check_all(fc.Options())
    consistent = inc == clash_key(s)
    us = np.sort(sec) * 1e6
    q = lambda p: float(us[min(len(us) - 1, int(p * len(us)))])  # noqa: E731
    row = dict(scenario=name, mode=mode, objects_moved=n_ids, steps=int(len(sec)), p50_us=q(0.50), p90_us=q(0.90), p99_us=q(0.99),
               max_us=float(us[-1]), mean_us=float(us.mean()), pairs_evaluated_mean=float(np.mean(ev)), pairs_evaluated_max=int(np.max(ev)),
               pairs_skipped_mean=float(np.mean(sk)), violations_min=int(np.min(totals)), violations_max=int(np.max(totals)),
               matches_full_check=bool(consistent))
    print(f"  {mode:>17}: p50 {row['p50_us']:8.1f} us  p99 {row['p99_us']:8.1f} us  max {row['max_us']:9.1f} us | pairs/step evaluated "
          f"{row['pairs_evaluated_mean']:6.1f} skipped {row['pairs_skipped_mean']:6.1f} | violations {row['violations_min']}..{row['violations_max']} | "
          f"same as full check: {consistent}", flush=True)
    assert consistent, "incremental result differs from the from-scratch check"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="L")
    args = ap.parse_args()
    rows = []
    m = fab.make_fab(**fab.SIZES[args.size])
    print(f"plant {args.size}: {len(m)} objects, {m.summary()['world_triangles'] / 1e6:.1f}M triangles")
    for name, spec in scenarios(m, np.random.default_rng(5)).items():
        print(name)
        for mode, kw in MODES.items():
            row = run(m, name, spec, mode, kw)
            row["plant"] = args.size
            rows.append(row)

    # the same edit in plants of different size: does latency depend on the size of the plant?
    print("the tool drag in plants of different size (exact mode)")
    sizes = []
    for size in ("S", "M", "L", "XL"):
        mm = fab.make_fab(**fab.SIZES[size])
        sc = scenarios(mm, np.random.default_rng(5))
        key = next(k for k in sc if k.startswith("tool"))
        print(f" {size}: {len(mm)} objects")
        row = run(mm, key, sc[key], "exact", {})
        row.update(plant=size, objects=len(mm))
        sizes.append(row)
    save("drag", dict(machine=machine(), plant=args.size, rows=rows, by_plant_size=sizes))


if __name__ == "__main__":
    main()
