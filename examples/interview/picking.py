"""Read-only viewport picking against the engine's committed, double precision meshes."""

import numpy as np


def first_hit(origin, direction, vertices, triangles, *, limit=float("inf")):
    """First t in [0, limit] for origin + t * direction, or None.

    The direction need not be normalized. For a segment from A to B use
    first_hit(A, B - A, vertices, faces, limit=1.). Both windings are visible.
    """
    d = np.asarray(direction, dtype=float)
    k = int(np.argmax(np.abs(d)))
    if not np.isfinite(d).all() or d[k] == 0.:
        return None
    # Shear into a frame where the ray is the dominant axis. Evaluate each
    # projected edge using shared vertex coordinates, including boundary hits.
    vertices = np.asarray(vertices, dtype=float) - origin
    i, j = (k + 1) % 3, (k + 2) % 3
    z = vertices[:, k]
    x = vertices[:, i] - z * (d[i] / d[k])
    y = vertices[:, j] - z * (d[j] / d[k])
    a, b, c = np.asarray(triangles).reshape(-1, 3).T
    u = x[b] * y[c] - y[b] * x[c]
    v = x[c] * y[a] - y[c] * x[a]
    w = x[a] * y[b] - y[a] * x[b]
    det = u + v + w
    inside = ((u >= 0.) & (v >= 0.) & (w >= 0.)) | ((u <= 0.) & (v <= 0.) & (w <= 0.))
    hit = inside & (det != 0.)
    if not hit.any():
        return None
    t = (u[hit] * z[a[hit]] + v[hit] * z[b[hit]] + w[hit] * z[c[hit]]) / det[hit] / d[k]
    t = t[(t >= 0.) & (t <= limit) & np.isfinite(t)]
    return float(t.min()) if t.size else None


def segment_candidates(origin, direction, lo, hi, limit):
    """Conservative ray/slab test over all world boxes, including parallel rays."""
    entry = np.zeros(len(lo))
    exit_at = np.full(len(lo), limit, dtype=float)
    for axis, step in enumerate(direction):
        low = np.nextafter(lo[:, axis], -np.inf) - origin[axis]
        high = np.nextafter(hi[:, axis], np.inf) - origin[axis]
        if step == 0.:
            exit_at[(low > 0.) | (high < 0.)] = -1.
            continue
        if step < 0.:
            low, high = high, low
        np.maximum(entry, low / step, out=entry)
        np.minimum(exit_at, high / step, out=exit_at)
    return np.flatnonzero(entry <= exit_at)


def pick_bodies(view, origin, direction, *, limit=float("inf")):
    """Visible local IDs in depth order. Instances of one asset stay distinct."""
    model = view.model
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    hits = []
    for index in segment_candidates(origin, direction, view._box_lo, view._box_hi, limit):
        i = int(index)
        if not view.visible_body(i):
            continue
        # Invert the rigid pose of this instance, keeping the ray parameter
        # comparable across differently translated and rotated instances.
        pose = view._committed[i]
        rotation = pose[:3, :3]
        vertices, triangles = model.geometry[model.mesh_names[model.mesh[i]]]
        depth = first_hit((origin - pose[:3, 3]) @ rotation, direction @ rotation,
                          vertices, triangles, limit=limit)
        if depth is not None:
            hits.append((depth, i))
    return [i for _, i in sorted(hits)]
