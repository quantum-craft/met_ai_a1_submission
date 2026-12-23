"""Continuous path check (Scene.sweep) on the synthetic plant.

For each planned motion: how long the sweep takes, how many pairs and distance queries it
needs, and where it says the motion must stop.  The answer is then checked the slow way:
the same motion replayed in small steps with move(), which must stay clean up to the
reported parameter and show a violation right after it.

    python bench/bench_sweep.py [--size L]
"""
import argparse
import time

import numpy as np

from bench_drag import T, scenarios
from common import fc, machine, save
from fabclash import fab


def best_of(f, n, times=None):
    out, best = None, None
    for _ in range(n):
        t0 = time.perf_counter()
        r = f()
        dt = time.perf_counter() - t0
        if times is not None:
            times.append(dt)
        if best is None or dt < best:
            best, out = dt, r
    return best, out


def many_movers(n, pitch, reach, repeats, opt):
    """n boxes on a grid, each sent its own way: every pair of movers is a pair to check."""
    from fabclash import shapes
    rng = np.random.default_rng(1)
    g = int(np.ceil(np.sqrt(n)))
    start = np.tile(np.eye(4), (n, 1, 1))
    start[:, :3, 3] = [(pitch * (i % g), pitch * (i // g), 0.25) for i in range(n)]
    goal = start.copy()
    goal[:, :2, 3] += rng.uniform(-reach, reach, (n, 2))
    s = fc.Scene()
    s.set_rule(0, 0, 0.05, fc.Policy.CHECK)
    z = np.zeros(n, dtype=np.uint32)
    s.add_instances(z + s.add_mesh(fc.Mesh(*shapes.box((0.5, 0.5, 0.5)))), start, z, np.zeros(n), z, z, np.zeros(n))
    s.check_all(opt)
    assert s.num_clashes == 0
    ids = np.arange(n, dtype=np.uint32)
    times = []
    best, r = best_of(lambda: s.sweep(ids, goal, opt, first_only=False), repeats, times)
    row = dict(objects=n, pitch_m=pitch, reach_m=reach, all_pairs=n * (n - 1) // 2, pairs=int(r["pairs"]), steps=int(r["steps"]),
               events=int(len(r["hits"]["t"])), sweep_ms=best * 1e3, sweep_median_ms=sorted(times)[len(times) // 2] * 1e3)
    print(f"{n} boxes {pitch} m apart, each moved up to {reach} m its own way\n    sweep {row['sweep_median_ms']:.2f} ms median, "
          f"{row['sweep_ms']:.2f} ms best ({row['pairs']} of {row['all_pairs']} mover pairs examined, {row['steps']} distance queries, "
          f"{row['events']} events)")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="L")
    ap.add_argument("--repeats", type=int, default=9)
    args = ap.parse_args()
    m = fab.make_fab(**fab.SIZES[args.size])
    s = m.build()
    opt = fc.Options()
    s.check_all(opt)
    assert s.num_clashes == 0
    sc = scenarios(m, np.random.default_rng(5))
    tool_ids = next(v[0] for k, v in sc.items() if k.startswith("tool"))
    prec_ids = next(v[0] for k, v in sc.items() if k.startswith("precision"))
    cart_ids = next(v[0] for k, v in sc.items() if k.startswith("cart"))
    lift = m.meta["lifts"][0]
    c = m.xf[cart_ids[0]][:3, 3]
    plans = [
        ("tool with work area and 14 hook-up lines, 2 m sideways", tool_ids, T(dx=2.0)),
        ("the same tool, 0.15 m sideways (stays clear)", tool_ids, T(dx=0.15)),
        ("the same tool, turned 30 degrees about its own axis", tool_ids, T(yaw=np.pi / 6, about=m.xf[tool_ids[0]][:3, 3])),
        ("precision instrument with work area and lines, 2 m sideways", prec_ids, T(dx=2.0)),
        ("cart pushed 15 m along an aisle", cart_ids, T(dx=15.0)),
        ("cart pushed 15 m while turning 90 degrees", cart_ids, T(dx=15.0, yaw=np.pi / 2, about=c)),
        ("lift car through the whole shaft", [lift["car"]], T(dz=lift["z_max"] - lift["z_min"] - 0.02)),
    ]
    rows = []
    for name, ids, D in plans:
        ids = np.array(ids, dtype=np.uint32)
        base = np.stack([m.xf[i] for i in ids])
        goal = np.einsum("ij,njk->nik", D, base)
        times = []
        dt, r = best_of(lambda: s.sweep(ids, goal, opt), args.repeats, times)
        dt_all, r_all = best_of(lambda: s.sweep(ids, goal, opt, first_only=False), 3)
        travel = max(np.linalg.norm(goal[k, :3, 3] - base[k, :3, 3]) for k in range(len(ids)))
        t = float(r["t_safe"])
        hit = None
        if len(r["hits"]["t"]):
            a, b = int(r["hits"]["a"][0]), int(r["hits"]["b"][0])
            hit = dict(pair=[m.tag[a], m.tag[b]], status=fc.STATUS_NAMES[int(r["hits"]["status"][0])],
                       certified=bool(r["hits"]["certified"][0]), distance=float(r["hits"]["distance"][0]),
                       required=float(r["hits"]["required"][0]))
        # The slow way: replay the motion in 400 steps (plus the reported parameter itself).
        def pose(u):
            return np.stack([fc.screw_pose(base[k], goal[k], u) for k in range(len(ids))])
        us = np.unique(np.concatenate([np.linspace(0, 1, 401), [t]]))
        t0 = time.perf_counter()
        first_bad = None
        for u in us:
            s.move(ids, pose(u), opt, True)
            if s.num_clashes and first_bad is None:
                first_bad = float(u)
        t_steps = time.perf_counter() - t0
        s.move(ids, base, opt, True)
        assert s.num_clashes == 0
        # sound: nothing before t_safe; and, when the event is certified, tight: a violation soon after it
        assert first_bad is None or first_bad > t, (name, first_bad, t)
        if hit and hit["certified"] and hit["status"] == "clearance":
            assert first_bad is not None and first_bad - t <= 1.0 / 400 + 1e-5, (name, first_bad, t)  # next replayed step
        row = dict(plan=name, objects=len(ids), travel_m=float(travel), sweep_us=dt * 1e6,
                   sweep_median_us=sorted(times)[len(times) // 2] * 1e6, sweep_all_us=dt_all * 1e6,
                   pairs=int(r["pairs"]), steps=int(r["steps"]), box_steps=int(r["box_steps"]), resting=int(r["resting"]), rigid=int(r["rigid"]),
                   sampled=int(r["sampled"]), certified=bool(r["certified"]), t_safe=t, safe_travel_m=float(t * travel),
                   events_all=int(len(r_all["hits"]["t"])), initial=int(len(r["initial"]["a"])), hit=hit,
                   stepping_first_violation_t=first_bad, stepping_401_moves_ms=t_steps * 1e3)
        rows.append(row)
        print(f"{name}\n    sweep {dt * 1e6:8.1f} us ({row['pairs']} pairs, {row['steps']} distance queries, {row['box_steps']} box steps, "
              f"{row['resting']} resting, {row['rigid']} on one motion, {row['sampled']} sampled) -> t_safe {t:.6f} = {t * travel:.4f} m"
              f"{'' if hit is None else '  first: ' + ' / '.join(hit['pair']) + ' ' + hit['status']}")
        print(f"    all events {dt_all * 1e6:8.1f} us ({row['events_all']} pairs)   stepping: first violation at t = {first_bad}, 401 moves took {t_steps * 1e3:.1f} ms")
    many = [many_movers(3000, 3.0, 0.8, args.repeats, opt), many_movers(3000, 1.2, 0.8, args.repeats, opt)]
    save("sweep", dict(machine=machine(), plant=args.size, objects=len(m), rows=rows, many=many))


if __name__ == "__main__":
    main()
