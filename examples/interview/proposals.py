"""Reproducible path, target, and alternative-layout checks without a viewport."""
from __future__ import annotations

import numpy as np

import controller as ctl
import fabclash as fc
from fabclash.layout import LayoutTrial


def _capture(sc):
    # Only this generated library declares every component to be positive material.
    return fc.measurement_snapshot(sc.editor, scene_id=sc.name, model=sc.model,
                                   assembly_meshes=range(len(sc.model.meshes)), strict=False)


def _path(snapshot, editor, goals, target_id):
    result = editor.preview(snapshot.revision, goals)
    if "sweep" not in result:
        raise RuntimeError(f"no sweep for {target_id}: {result}")
    sweep = result["sweep"]
    h, hits = sweep["hits"], []
    for k in range(len(h["a"])):
        a, b = int(h["a"][k]), int(h["b"][k])
        status = fc.STATUS_NAMES[int(h["status"][k])]
        # The sweep ABI has no face IDs. Unknown hits can contain placeholder
        # zeros even when the objects are still separated.
        known = status != "unknown"
        hits.append(dict(**snapshot.labels(a, b), pose_kind="path_event", target_id=target_id,
                         point_kind="sweep_witness" if known else "unavailable",
                         method="conservative_advancement",
                         t=float(h["t"][k]), t_clear=float(h["t_clear"][k]),
                         status=status,
                         certified=bool(h["certified"][k]), violating=bool(h["violating"][k]),
                         pa_m=h["pa"][k].tolist() if known else None,
                         pb_m=h["pb"][k].tolist() if known else None,
                         distance_m=float(h["distance"][k]) if known else None,
                         required_m=float(h["required"][k])))
    initial = fc.clash_table(snapshot._scene, clashes=sweep["initial"])
    certified = bool(sweep["certified"]) and not initial
    return dict(status=result["status"], certified=certified, hits=hits,
                t_safe=float(sweep["t_safe"]) if certified else None, initial=initial)


def _measure(snapshot, raw, scope, kind, target_id=None, t=None):
    from fabclash.detail import detail_rows
    rows = detail_rows(snapshot, raw, scope=scope, pose_kind=kind, target_id=target_id, t=t)
    if [(r["a"], r["b"]) for r in raw] != [(r["a"], r["b"]) for r in rows]:
        raise RuntimeError("detail rows changed the policy inventory")
    return rows


def _finish(snapshot, result, groups):
    # Completion is scoped to the policy inventory, not a geometric audit of all solids.
    issues = snapshot.asset_issues()
    pending = sum(not row["complete"] for rows in groups for row in rows)
    result.update(coverage="reported_policy_pairs", asset_issues=issues,
                  units=dict(position="m", distance="m", volume="m3"),
                  pending_count=pending, complete=not issues and pending == 0)
    return result


def drag_report():
    """Every frame uses absolute slider goals. The sweep always starts at home."""
    demo = ctl.Demo()
    sc = demo.open("move")
    sn = _capture(sc)
    trial = LayoutTrial(sn, editor=sc.editor)
    frames = []
    expected = {180: None, 190: "clearance", 210: "contact", 215: "hard", 1000: None}
    for mm in (180, 190, 210, 215, 1000, 215, 180):
        goals = demo.targets(mm)
        frame = trial.update(goals)
        target_id = frame["target_id"]
        path = _path(sn, sc.editor, goals, target_id)
        target, raw = trial.settle(target_id)
        status = expected[mm]
        if (len(raw) != (14 if status else 0) or any(r["status"] != status for r in raw)
                or path["status"] != ("CLEAR" if mm == 180 else "BLOCKED")):
            raise RuntimeError(f"unexpected path or endpoint result at {mm} mm")
        rows = _measure(target, raw, "drag", "target", target_id)
        frame.pop("affected")  # Clean start. All current violations are affected.
        frame.update(offset_mm=mm, rows=rows, full_match=True, path=path, path_checked=True)
        frames.append(frame)
        if mm == 1000:
            # A concrete violating pose on this same path, separate from both
            # the conservative stop and the endpoint. No first/deepest claim.
            t = 215 / mm
            sample, clashes = trial.settle(target_id, pose_kind="path_sample", t=t)
            if len(clashes) != 14 or any(r["status"] != "hard" for r in clashes):
                raise RuntimeError("path sample missed a planted overlap")
            path_sample = dict(target_id=target_id, pose_kind="path_sample", offset_mm=215, t=t,
                               rows=_measure(sample, clashes, "drag", "path_sample", target_id, t))
    if (not sn.is_current(sc.editor)
            or any(not np.array_equal(demo.pose(i), xf) for i, xf in sc.home.items())):
        raise RuntimeError("trial changed a committed pose")
    data = dict(sn.context(), scope="drag", moved_count=len(sc.subject), frames=frames,
                path_sample=path_sample, original_unchanged=True)
    return _finish(sn, data, [f["rows"] for f in frames] + [path_sample["rows"]])


def _proposal(sn, editor, goals, count):
    trial = LayoutTrial(sn, editor=editor)
    p = trial.update(goals)
    target, raw = trial.settle(p["target_id"], pose_kind="alternative")
    if (p["after_count"] != count
            or any(not np.array_equal(target._scene.transform(i), goal) for i, goal in goals.items())):
        raise RuntimeError(f"unexpected layout result for {sorted(goals)}")
    p.pop("affected")
    p.update(pose_kind="alternative", full_match=True,
             targets=[dict(id=i, transform=xf.tolist()) for i, xf in goals.items()],
             rows=_measure(target, raw, "layout", "alternative", p["target_id"]))
    return p


def layout_report():
    """Compare independent endpoint proposals. No proposal authorizes a transport."""
    demo = ctl.Demo()
    base = demo.open("clean").model
    sc = demo.open("injected")
    sn = _capture(sc)
    original = fc.clash_table(sc.editor)
    original_rows = _measure(sn, original, "layout", "committed")
    if len(original_rows) != 12:
        raise RuntimeError("unexpected injected layout")
    proposals, combined = [], {}
    for i, dy, count in ((13692, None, 11), (13833, 300, 12), (13833, 500, 11), (13833, 1500, 10)):
        if dy is None:
            # The two scenarios share stable generator IDs for the original assets.
            if (base.tag[i], base.mesh[i]) != (sc.model.tag[i], sc.model.mesh[i]):
                raise RuntimeError("machine source identity mismatch")
            goal = base.xf[i].copy()  # restore the entire transform, including rotation
        else:
            goal = sn._scene.transform(i).copy()
            goal[1, 3] += dy / 1000.
        p = _proposal(sn, sc.editor, {i: goal}, count)
        p.update(object_id=i, dy_mm=dy)
        proposals.append(p)
        if dy in (None, 1500):
            combined[i] = goal
    # Two independent destinations in one native move. Never assume that the
    # union of the single-object fixes is safe against mover/mover collisions.
    batch = _proposal(sn, sc.editor, combined, 9)
    if (not sn.is_current(sc.editor) or fc.clash_table(sc.editor) != original
            or any(not np.array_equal(demo.pose(i), sn._scene.transform(i)) for i in (13692, 13833))):
        raise RuntimeError("proposal mutated the source layout")
    data = dict(sn.context(), scope="layout", proposals=proposals, batch=batch, original_count=len(original),
                original_rows=original_rows, original_unchanged=True, path_checked=False)
    return _finish(sn, data, [original_rows, batch["rows"]] + [p["rows"] for p in proposals])


def layout_commit_report():
    """Repeat the two UI decisions on one live editor and re-scan the accepted design."""
    from inspection import Inspector, STAIR_PAIR
    from motion import Motion

    demo = ctl.Demo()
    demo.open("injected")
    demo.select_stair_machine()
    before = Inspector(demo)
    def states(rows):
        return {(r["a"], r["b"], r["status"]) for r in rows}

    initial = states(demo.check_plant().rows)
    attempts = []
    for layout, mm in ((False, 4000), (True, 1000), (True, 4000)):
        edit = Motion(demo, before.snapshot, layout=layout)
        reply, frame = edit.preview(mm)
        _, rows = edit.settle(frame["target_id"])
        accepted = edit.can_commit(mm)
        result = edit.commit(mm) if accepted else None
        attempts.append(dict(mode="Layout" if layout else "Move", offset_x_mm=mm,
                             path_checked=frame["path_checked"], path_status=frame["path_status"],
                             endpoint=frame["end_status"], reason=reply.reason,
                             affected=len(rows), can_commit=accepted,
                             commit_status=result.status if result else None, revision=demo.revision))
    current = Inspector(demo)
    after = states(demo.check_plant().rows)
    structures = current.scan("equipment_structure")
    if (len(initial) != 12 or initial - after != {(*STAIR_PAIR, "hard")} or after - initial
            or demo.revision != 1 or structures["rows"] or not structures["complete"]
            or [a["can_commit"] for a in attempts] != [False, False, True]
            or attempts[-1]["commit_status"] != "ACCEPTED"):
        raise RuntimeError("unexpected layout or equipment vs structure result")
    return dict(scope="layout_commit", coverage="affected_policy_pairs", complete=True,
                before_count=len(initial), after_count=len(after), resolved=list(STAIR_PAIR),
                equipment_structure_after=len(structures["rows"]), attempts=attempts)


def _example(r):
    metric = []
    if r["shortfall_m"] is not None:
        metric.append(f"shortfall {r['shortfall_m'] * 1000:.3f} mm")
    if r["overlap_m3"] is not None:
        v = r["overlap_m3"]
        metric.append(f"overlap {v * 1000:.3f} L" if v >= .001 else f"overlap {v * 1e6:.3f} cm^3")
    point = r.get("point_m") or r["pa_m"]
    if point is not None:
        metric.append("world m (" + ", ".join(f"{x:.6f}" for x in point) + ")")
    if not r["complete"]:
        metric.append(f"REVIEW {r['reason']}")
    print(f"    pair #{r['a']} / #{r['b']}: " + ", ".join(metric))


def print_report(data):
    print(f"\n=== {data['scope']}  {data['coverage']}  complete={data['complete']}")
    if data["scope"] == "layout_commit":
        for a in data["attempts"]:
            print(f"  {a['mode']} +X {a['offset_x_mm']} mm   path {a['path_status']}   "
                  f"target {a['endpoint']}   {a['commit_status'] or 'not applied'}   rev {a['revision']}")
        print(f"  Design only. Plant {data['before_count']} -> {data['after_count']}, "
              f"resolved {data['resolved']}, equipment x building {data['equipment_structure_after']}")
        return
    if data["scope"] == "drag":
        for f in data["frames"]:
            path, rows = f["path"], f["rows"]
            status = rows[0]["status"] if rows else "-"
            print(f"  {f['target_id']} {f['offset_mm']:4} mm: {len(rows)} {status}; path {path['status']}")
            if path["hits"]:
                h = path["hits"][0]
                print(f"    limit at {h['t'] * f['offset_mm']:.3f} mm, violating={h['violating']}")
            if rows:
                _example(rows[0])
        s = data["path_sample"]
        print(f"  {s['target_id']} separate path sample t={s['t']}, {len(s['rows'])} overlaps")
        _example(s['rows'][0])
    else:
        print("  Endpoint checks only. Transport not assessed.")
        _example(next(r for r in data["original_rows"] if (r["a"], r["b"]) == (11496, 13692)))
        for p in data["proposals"]:
            action = "restore design" if p["dy_mm"] is None else f"+Y {p['dy_mm']} mm"
            print(f"  {p['target_id']} #{p['object_id']} {action}: {p['before_count']} -> {p['after_count']}")
            for category in ("resolved", "added", "changed", "pending"):
                for change in p["delta"][category]:
                    print(f"    {category} #{change['a']} / #{change['b']}: "
                          f"{change['before'] or '-'} -> {change['after'] or '-'}")
        p = data["batch"]
        print(f"  {p['target_id']} batch: restore #13692 and #13833 +Y 1500 mm: "
              f"{p['before_count']} -> {p['after_count']}")
    if not data["complete"]:
        print(f"  REVIEW: {len(data['asset_issues'])} asset issues, {data['pending_count']} pending details")
    print("  Every target matches a full policy scan. Original unchanged.")
