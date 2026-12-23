"""Policy-independent broad phase for an audit of positive intersection volume."""
from __future__ import annotations

from operator import index

import numpy as np

from . import fab
from .reports import EQUIPMENT, _class_ids


def _directed_add(a, b, upper):
    """Round an array of binary64 sums outwards, preserving exact equality.

    TwoSum recovers the rounding residual under round-to-nearest. Advancing by
    one ulp unconditionally would send every perfectly aligned support plane
    to the Boolean solver. Dropping the residual can miss a thin intersection.
    """
    s = a + b
    z = s - a
    residual = (a - (s - z)) + (b - z)
    inward = residual > 0 if upper else residual < 0
    return np.nextafter(s, np.inf if upper else -np.inf, out=s, where=inward)


def _world_bounds(scene, ids):
    """Enclose the input boxes in world space without clearance or contact epsilons."""
    assets = {}
    for i in ids:
        m = scene.mesh_of(i)
        if m not in assets:
            mesh = scene.mesh(m)
            assets[m] = mesh.lo, mesh.hi
    lo, hi = np.array([assets[scene.mesh_of(i)] for i in ids]).transpose(1, 0, 2)
    xf = np.array([scene.transform(i) for i in ids])
    lower = upper = xf[:, :3, 3]
    # Each output coordinate is t + sum_j R_ij * x_j. Select the extremising
    # local endpoint by sign. Products by 0 and +/-1 are exact. Widen every
    # other product, even if R is extremely close to an axis permutation.
    with np.errstate(under="ignore"):
        for j in range(3):
            r = xf[:, :3, j]
            left, right = lo[:, j, None], hi[:, j, None]
            a, b = np.where(r < 0., right, left), np.where(r < 0., left, right)
            p, q = r * a, r * b
            widen = (r != 0.) & (np.abs(r) != 1.)
            np.nextafter(p, -np.inf, out=p, where=widen & (a != 0.))
            np.nextafter(q, np.inf, out=q, where=widen & (b != 0.))
            lower = _directed_add(lower, p, False)
            upper = _directed_add(upper, q, True)
    return lower, upper


def _sweep_axis(lo, hi):
    """Choose the axis with the fewest overlapping one-dimensional pairs."""
    best = None
    for axis in range(3):
        order = np.argsort(lo[:, axis], kind="stable")
        ends = np.searchsorted(lo[order, axis], hi[order, axis], side="left")
        count = int(np.maximum(0, ends - 1 - np.arange(len(order))).sum(dtype=np.int64))
        if best is None or count < best[0]:
            best = count, axis, order, ends
    return best[1:]


def volume_candidates(snapshot, *, scope="all", max_pairs=100000, equipment_classes=EQUIPMENT):
    """Enumerate possible positive-volume pairs, independent of business rules.

    'all' includes all live instances, even virtual zones, same-group members
    and structure against structure. 'equipment_structure' only restricts
    classes. Test for positive overlap on all axes, so equality alone is safe
    to discard for volume. This is not a contact or clearance query.

    The limit bounds retained pairs, not the count. On overflow the retained
    subset follows sweep order, then is sorted by ID. 'complete' means only
    that this candidate list is untruncated. The caller must check asset
    diagnostics and resolve each retained pair before certifying the geometry.
    """
    if scope not in ("all", "equipment_structure"):
        raise ValueError("unknown audit scope")
    if isinstance(max_pairs, (bool, np.bool_)) or index(max_pairs) < 0:
        raise ValueError("max_pairs must be a nonnegative integer")
    limit = index(max_pairs)
    scene = snapshot._scene
    ids = [i for i in range(scene.num_instances) if scene.alive(i)]
    roles = scope == "equipment_structure"
    possible = len(ids) * (len(ids) - 1) // 2
    if roles:
        allowed = set(_class_ids(equipment_classes)) | {fab.STRUCT}
        ids = [i for i in ids if scene.class_of(i) in allowed]
        structure = np.array([scene.class_of(i) == fab.STRUCT for i in ids], dtype=bool)
        buildings = int(structure.sum())
        possible = buildings * (len(ids) - buildings)

    pairs, count, axis = [], 0, None
    if possible:
        lo, hi = _world_bounds(scene, ids)
        axis, order, ends = _sweep_axis(lo, hi)
        u, v = (axis + 1) % 3, (axis + 2) % 3
        lo, hi = lo[order].T.copy(), hi[order].T.copy()
        ordered = np.asarray(ids)[order]
        if roles:
            structure = structure[order]
        for i, stop in enumerate(ends):
            if stop <= i + 1:
                continue
            # Only the current interval's forward neighbours are examined.
            # This excludes self pairs, but keeps both possible role orders.
            seg = slice(i + 1, stop)
            keep = ((lo[u, seg] < hi[u, i]) & (hi[u, seg] > lo[u, i])
                    & (lo[v, seg] < hi[v, i]) & (hi[v, seg] > lo[v, i]))
            if roles:
                keep &= structure[seg] != structure[i]
            n = int(np.count_nonzero(keep))
            if n and count < limit:
                a = int(ordered[i])
                for b in ordered[seg][keep][:limit - count].tolist():
                    pairs.append((a, b) if a < b else (b, a))
            count += n

    pairs.sort()
    return dict(scope=scope, objects=len(ids), possible_pairs=possible, axis=axis,
                coverage="positive_volume_candidates_only", pairs=pairs, pair_count=count,
                max_pairs=limit, omitted_count=count - len(pairs), complete=count == len(pairs),
                reason=None if count == len(pairs) else "pair_limit")
