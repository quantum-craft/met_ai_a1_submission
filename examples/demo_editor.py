"""A tour of the engine on a synthetic wafer fab: check the plant, break it in known
ways, then edit it interactively.

    python examples/demo_editor.py [--size XS|S|M|L|XL|XXL|L16]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import fabclash as fc  # noqa: E402
from fabclash import fab, shapes  # noqa: E402


def label(m, i):
    f = m.floor[i]
    return f"{m.tag[i]}#{i}" + (f" (storey {f})" if f >= 0 else "")


def gap_label(rows):
    if rows[0]["status"] in ("hard", "contained"):
        return "overlap"
    if rows[0]["status"] == "unknown" or any(r["distance"] is None for r in rows):
        return "review"
    prefix = "" if all(r["exact"] for r in rows) else "<= "
    return f"{prefix}{min(r['distance'] for r in rows) * 1e3:.1f} mm apart"


def table(scene, m, limit=12):
    rows = fc.clash_table(scene, names=[label(m, i) for i in range(len(m))])
    for r in rows[:limit]:
        gap = gap_label([r])
        print(f"    {r['status']:9s} {r['name_a']}  /  {r['name_b']}: {gap}, {r['required'] * 1e3:6.0f} mm required")
    if len(rows) > limit:
        print(f"    ... and {len(rows) - limit} more")
    return rows


def report(x, sign, rows, m):
    """One line per kind of event: what appeared (+), went away (-) or changed status (~) at this step."""
    groups = {}
    for r in rows:
        groups.setdefault((r["status"], m.tag[r["a"]], m.tag[r["b"]]), []).append(r)
    for (status, ta, tb), g in sorted(groups.items()):
        gap = gap_label(g)
        what = {"+": status, "-": "cleared", "~": f"now {status}"}[sign]
        detail = "" if sign == "-" else f"  ({gap}, {g[0]['required'] * 1e3:.0f} mm required)"
        print(f"    x = {x:5.3f} m  {sign} {what:13s} {len(g):2d} x  {ta} / {tb}{detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="S", choices=list(fab.SIZES))
    args = ap.parse_args()

    # ---- 1. the plant, and the plant-wide check (scenario 3)
    t0 = time.perf_counter()
    m = fab.make_fab(**fab.SIZES[args.size])
    sm = m.summary()
    scene = m.build()
    print(f"plant {args.size}: {sm['objects']:,} objects placed from {sm['assets']} assets, {sm['world_triangles']:,} triangles, "
          f"{sm['floors']} storeys, {sm['size_m'][0]:.0f} x {sm['size_m'][1]:.0f} x {sm['size_m'][2]:.0f} m "
          f"(generated and loaded in {time.perf_counter() - t0:.1f} s)")
    st = scene.check_all()
    print(f"plant-wide check: {st['candidates']:,} candidate pairs out of {sm['objects'] * (sm['objects'] - 1) // 2:,}, "
          f"{st['touching']:,} of them in contact, {st['clashes']} violations, {st['t_total'] * 1e3:.1f} ms on {fc.hardware_threads()} threads")
    assert st["clashes"] == 0, "the generated plant is clean by construction"

    # ---- 2. break the design in known ways; the checker must report exactly those
    bad = m.copy()
    expected, moved, added = fab.inject_violations(bad)
    broken = bad.build()
    st = broken.check_all()
    print(f"\nafter injecting {len(moved) + len(added)} design errors: {st['clashes']} violations in {st['t_total'] * 1e3:.1f} ms")
    rows = table(broken, bad)
    got = {(r["a"], r["b"]): r["status"] for r in rows}
    want = {(e["a"], e["b"]): str(e["status"]).lower() for e in expected}
    print(f"    expected {len(want)} pairs, reported {len(got)}; identical: {got == want}")

    # ---- 3. interactive editing (scenario 1): drag a tool, with its work area and hook-up lines, towards its neighbour
    lots = [L for L in m.lots if L["kind"] == "cleanroom" and L["content"] == "tool" and not L.get("rotated")]
    tool = lots[len(lots) // 2]["tools"][0]
    ids = np.array([tool["id"], tool["access"], *tool["hookups"]], dtype=np.uint32)
    base = np.stack([m.xf[i] for i in ids])
    print(f"\ndragging {label(m, tool['id'])} with its work area and {len(tool['hookups'])} hook-up lines, 5 mm per step:")
    seen, lat = {}, []
    xs = np.concatenate([np.linspace(0, 2.0, 401)[1:], np.linspace(2.0, 0, 401)[1:]])
    for k, x in enumerate(xs):
        X = base.copy()
        X[:, 0, 3] += x
        t0 = time.perf_counter()
        scene.move(ids, X, rigid_group=True)  # the group moves as one rigid body: results inside it are kept
        lat.append(time.perf_counter() - t0)
        now = {(r["a"], r["b"]): r for r in fc.clash_table(scene)}
        report(x, "+", [now[k] for k in now.keys() - seen.keys()], m)
        report(x, "-", [seen[k] for k in seen.keys() - now.keys()], m)
        report(x, "~", [now[k] for k in now.keys() & seen.keys() if now[k]["status"] != seen[k]["status"]], m)
        seen = now
    lat = np.sort(np.array(lat)) * 1e6
    print(f"    {len(xs)} steps, Python call included: median {lat[len(lat) // 2]:.0f} us, 99th percentile {lat[int(0.99 * len(lat))]:.0f} us; "
          f"violations at the end: {scene.num_clashes}")

    # the incremental state must be what a from-scratch check computes
    inc = sorted((r["a"], r["b"], r["status"]) for r in fc.clash_table(scene))
    scene.check_all()
    assert inc == sorted((r["a"], r["b"], r["status"]) for r in fc.clash_table(scene))
    print("    incremental result identical to a from-scratch check: True")

    # the same question asked ahead of time: how far along the 2 m may this group travel?
    goal = base.copy()
    goal[:, 0, 3] += 2.0
    t0 = time.perf_counter()
    path = scene.sweep(ids, goal)
    dt = time.perf_counter() - t0
    hit = path["hits"]
    print(f"\npath check of the whole 2 m move, before moving anything ({dt * 1e6:.0f} us, {path['pairs']} pairs, "
          f"{path['steps']} distance queries, certified: {path['certified']}):")
    print(f"    clear for the first {path['t_safe'] * 2.0:.4f} m; then {m.tag[int(hit['a'][0])]} / {m.tag[int(hit['b'][0])]} "
          f"comes within {hit['required'][0] * 1e3:.0f} mm ({fc.STATUS_NAMES[int(hit['status'][0])]})")

    # ---- 4. the GPU filter, if this build has it
    if fc.has_cuda:
        try:
            gpu = fc.Gpu()
        except RuntimeError as e:
            print(f"\nCUDA build, but no usable device: {e}")
            return
        ref = sorted((r["a"], r["b"], r["status"]) for r in fc.clash_table(broken))
        broken.check_all_gpu(gpu)  # the first call uploads the assets and warms the device up
        st = broken.check_all_gpu(gpu)
        same = ref == sorted((r["a"], r["b"], r["status"]) for r in fc.clash_table(broken))
        print(f"\nGPU filter on {gpu.device}: {st['filter_clear']:,} of {st['filter_pairs']:,} pairs proven clear in float32 "
              f"({st['t_kernel'] * 1e3:.2f} ms kernel), result identical to the CPU check: {same}")


if __name__ == "__main__":
    main()
