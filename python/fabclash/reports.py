"""Scoped, fixed-pose policy checks and radius queries for a captured snapshot."""
from __future__ import annotations

from operator import index

import numpy as np

from . import Policy, clash_table, fab
from .measure import _id, _number, measure_clearance

EQUIPMENT = (fab.TOOL, fab.PRECISION, fab.UTILITY, fab.POWER, fab.AMHS, fab.MOVER)


def _class_ids(classes):
    values = set()
    for c in classes:
        if isinstance(c, (bool, np.bool_)) or not 0 <= index(c) < 64:
            raise ValueError("invalid class")
        values.add(index(c))
    if not values or fab.STRUCT in values:
        raise ValueError("equipment must be nonempty and exclude STRUCT")
    return sorted(values)


def _sheet_status(snap, row):
    """The low-level solid kernel may report containment for a declared sheet."""
    a, b = row["a"], row["b"]
    if row["status"] == "unknown":
        return "unknown"
    r = measure_clearance(snap, a, b, max_visits=snap._opts.max_visits)
    if r["surface_gap_m"] is None:
        return "unknown"
    if r["upper_m"] <= snap._opts.eps_touch:
        return "contact" if r["policy"] == "CHECK" else None
    if r["lower_m"] <= snap._opts.eps_touch:
        return "unknown"
    if r["lower_m"] > r["threshold_m"]:
        return None
    return "clearance" if r["upper_m"] <= r["threshold_m"] else "unknown"


def scan_plant(snapshot, *, scope="all", equipment_classes=EQUIPMENT):
    """Check either all applicable rules or equipment against structure.

    Results are a policy inventory. Never infer a volume from the distance column.
    The snapshot's scene and its current violation list are not replaced.
    """
    return _inventory(snapshot, scope, equipment_classes, flag_unions=True)


def _inventory(snapshot, scope, equipment_classes, *, flag_unions=False):
    """The detail layer measures unions itself. Avoid a second candidate walk.

    Invalid assets still require pending IDs, including in a zero-row report.
    """
    if scope not in ("all", "equipment_structure"):
        raise ValueError("unknown scan scope")
    sn = snapshot
    s, opts = sn._scene.fork(), sn._opts.copy()
    # Work on this scan only. Retain the original public rules in the snapshot
    # so a rejected pose can lose its authorisation without inheriting a waiver.
    for a, b in sn._supports:
        s.set_pair_policy(a, b, Policy.ALLOW_CONTACT)
    opts.any_hit, opts.classify = False, True
    roles = _class_ids(equipment_classes) if scope == "equipment_structure" else None
    counts = {}
    relevant = []
    for i in range(s.num_instances):
        if not s.alive(i):
            continue
        c = s.class_of(i)
        if roles is None or c == fab.STRUCT or c in roles:
            relevant.append(i)
            counts[c] = counts.get(c, 0) + 1
    issues = sn.asset_issues(relevant)
    if roles is not None:
        stats, clashes = s.check_roles(roles, [fab.STRUCT], opts)
        possible = sum(counts.get(c, 0) for c in roles) * counts.get(fab.STRUCT, 0)
    else:
        stats = s.check_all(opts)
        clashes = s.clashes()
        possible = len(relevant) * (len(relevant) - 1) // 2

    # The asset error is report-wide even with zero candidates. Unresolved
    # containment only concerns overlapping boxes, not every remote object.
    pending = set()
    if issues or (flag_unions and sn._assemblies):
        aa, bb, _ = (s.role_candidates(roles, [fab.STRUCT], opts)
                     if roles is not None else s.candidates(opts))
        for a, b in zip(aa.tolist(), bb.tolist()):
            if (a not in sn._issues and b not in sn._issues and
                    (not flag_unions or (s.mesh_of(a) not in sn._assemblies
                                         and s.mesh_of(b) not in sn._assemblies))):
                continue
            la, ha = s.world_box(a)
            lb, hb = s.world_box(b)
            if not any(ha < lb) and not any(hb < la):
                pending.add((a, b))
    rows = []
    for row in clash_table(s, clashes=clashes):
        a, b = row["a"], row["b"]
        required, policy = s.rule_for(a, b)
        sheet = a in sn._surfaces or b in sn._surfaces
        if sheet:
            row["status"] = _sheet_status(sn, row)
            if row["status"] is None:
                continue
        if row["status"] == "unknown":
            pending.add((a, b))
        row.update(sn.labels(a, b))
        row.update(policy=policy.name, required_m=required, surface_only=sheet,
                   quality="provisional" if (a, b) in pending else "policy_check",
                   scope=scope, overlap_m3=None)
        rows.append(row)
    return dict(**sn.context(), scope=scope, objects=len(relevant), possible_pairs=possible,
                equipment_classes=roles, class_counts=counts, candidates=stats["candidates"],
                rows=rows, pending_pairs=sorted(pending), pending_count=len(pending),
                asset_issues=issues, complete=not issues and not pending,
                surface_ids=sorted(sn._surfaces.intersection(relevant)),
                coverage="policy_only", reported_count=len(rows), native_stats=stats)


def measure_columns(snapshot, radius_m, *, instruments=None, columns=None, abs_tol_m=1e-9):
    """All surface distances within a closed radius, not a nearest-neighbour query.

    Name-based defaults refer to the synthetic plant. For other data supply both
    ID lists explicitly. The radius never changes any clearance rule.
    """
    s = snapshot._scene
    radius = _number(radius_m, "radius_m")
    tol = _number(abs_tol_m, "abs_tol_m", positive=True)
    if instruments is None:
        instruments = (i for i in range(s.num_instances)
                       if s.alive(i) and s.class_of(i) == fab.PRECISION)
    if columns is None:
        if all(name is None for name in snapshot._names):
            raise ValueError("column IDs or source component labels are required")
        columns = (i for i in range(s.num_instances)
                   if s.alive(i) and s.class_of(i) == fab.STRUCT and snapshot._names[i] == "column")
    units = sorted({_id(s, i) for i in instruments})
    cols = sorted({_id(s, i) for i in columns})
    if set(units).intersection(cols):
        raise ValueError("equipment and column lists must be disjoint")
    issues = snapshot.asset_issues(units + cols)
    rows = []
    candidates = 0
    if units and cols:
        lo, hi = np.array([s.world_box(i) for i in cols]).transpose(1, 0, 2)
        def scale_of(i):
            # World positions can be small after subtracting a large local origin.
            return s.mesh(s.mesh_of(i)).max_abs + abs(s.transform(i)[:3, 3]).max()
        scale = np.array([scale_of(i) for i in cols])
        for i in units:
            a, b = s.world_box(i)
            gap = np.maximum(0., np.maximum(a - hi, lo - b))
            # Keep equality and possible reconstruction error at large world coordinates.
            magnitude = np.maximum(scale, max(scale_of(i), radius))
            guard = np.maximum(1e-9, 128 * np.finfo(float).eps * magnitude)
            for k in np.flatnonzero(np.linalg.norm(gap, axis=1) <= radius + guard):
                candidates += 1
                row = measure_clearance(snapshot, i, cols[k], abs_tol_m=tol)
                if row["lower_m"] is not None and row["lower_m"] > radius:
                    continue
                row["radius_boundary"] = row["upper_m"] is None or row["upper_m"] > radius
                rows.append(row)
    pending = sum(not r["complete"] or r["radius_boundary"] for r in rows)
    cross = sum(r["floor_a"] != r["floor_b"] for r in rows
                if r["floor_a"] is not None and r["floor_b"] is not None)
    return dict(**snapshot.context(), scope="column_radius", radius_m=radius, rows=rows,
                instruments=len(units), columns=len(cols), possible_pairs=len(units) * len(cols),
                candidates=candidates, cross_floor=cross, asset_issues=issues,
                complete=not issues and not pending, pending_count=pending)
