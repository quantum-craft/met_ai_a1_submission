"""Object location from committed world bounds, independent of Kit and the solver."""
import numpy as np


def fit_distance(radius, aspect, fov_ratio):
    """Fit a sphere in the narrower dimension of a perspective view."""
    tangent = .5 * fov_ratio / max(1., aspect)
    return max(.2, 1.12 * radius * np.hypot(1., tangent) / tangent)


def _directions():
    for elevation in (32, 16, 55, 75):
        el = np.deg2rad(elevation)
        for offset in (0, 90, -90, 180, 45, -45, 135, -135):
            az = np.deg2rad(-56 + offset)
            yield (np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el))


_DIRECTIONS = np.array(list(_directions()))


def locate_view(lo, hi, i, *, aspect, fov_ratio, cut=None, hidden=()):
    """Prefer visible context, then a temporary cut at the object's top, then isolation.

    A box hit can conservatively reject an open direction through a hollow mesh.
    Only the line to the centre is tested, not the visibility of every pixel.
    """
    target = .5 * (lo[i] + hi[i])
    radius = .5 * np.linalg.norm(hi[i] - lo[i])
    distance = fit_distance(radius, aspect, fov_ratio)
    rays = _DIRECTIONS * distance

    # Cull distant obstacles once, including on large imported sites. The target
    # itself, including its original instance, must never count as an obstacle.
    near = np.all((lo <= target + distance) & (hi >= target - distance), axis=1)
    near[i] = False
    near[list(hidden)] = False
    low, high = lo[near] - target, hi[near] - target
    bottom = lo[near, 2]

    top = max(float(hi[i, 2]), np.nextafter(lo[i, 2], np.inf))
    for mode, height in (("context", cut), ("cut", top)):
        if height is not None and lo[i, 2] >= height:
            continue
        if mode == "cut" and cut is not None and lo[i, 2] < cut <= top:
            continue  # a higher cut would only add more obstructions
        a, b = (low, high) if height is None else (low[bottom < height], high[bottom < height])
        for ray in rays:
            # All candidate components are nonzero. Intersect the closed
            # segment, rejecting views embedded in walls or inside a roof.
            u, v = a / ray, b / ray
            enter = np.minimum(u, v).max(axis=1)
            leave = np.maximum(u, v).min(axis=1)
            if not np.any((enter <= leave) & (leave >= 0.) & (enter <= 1.)):
                return target + ray, target, mode, height
    return target + rays[0], target, "isolated", cut


def gap_frame(model, poses, a, b, *, aspect, fov_ratio, previous=None, close=True, view=None):
    """Fit a gap broadside. Rank lines of sight to both true endpoints and the midpoint.

    Test both meshes exactly, and avoid lines through surrounding boxes even
    when initially isolated. The last value is a lens multiplier,
    so a small gap can fill the frame without putting the near plane in it.
    """
    from picking import first_hit, segment_candidates

    a, b = np.asarray(a, float), np.asarray(b, float)
    mid = .5 * (a + b)
    gap = np.linalg.norm(b - a)
    if gap <= 0:
        return None
    axis = (b - a) / gap
    # Sweep the plane normal to the measurement, including directions below
    # the horizon for gaps under an overhang. Do not aim straight up or down.
    basis = np.eye(3)[np.argmin(abs(axis))]
    u = np.cross(axis, basis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.arange(24) * np.pi / 12
    directions = np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)
    preferred = np.array([.3, -.9, .35]) if previous is None else np.asarray(previous) - mid
    preferred = preferred / max(1.e-12, np.linalg.norm(preferred))
    factor = .36 if close else .18
    distance = gap * max(1., aspect) / (fov_ratio * factor)
    back = max(.25, distance)
    zoom = min(18., back / distance)
    # A small pitch often shows the two opposing faces better than the edge.
    scores = .4 * (directions @ preferred) - abs(directions[:, 2] - .28)
    rays = []
    for i, pose in poses.items():
        verts, tris = model.geometry[model.mesh_names[model.mesh[i]]]
        rot, t = pose[:3, :3], pose[:3, 3]
        rays.append((verts, tris, rot, t, (np.array([a, b, mid]) - t) @ rot))

    def crowd(eye):
        if not len(lo):
            return 0
        return sum(len(segment_candidates(eye, point - eye, lo, hi, 1. - 1.e-7))
                   for point in (a, b, mid))

    lo = hi = ()
    if view is not None:
        candidates = np.all((view._box_lo <= mid+back) & (view._box_hi >= mid-back), axis=1)
        candidates[list(poses)] = False
        if view.cut_height is not None:
            candidates &= view._low_z < view.cut_height
        if not view._volumes:
            candidates[list(view._volume_ids)] = False
        lo, hi = view._box_lo[candidates], view._box_hi[candidates]
    # In an enclosed room the nominal camera can be behind a wall. Move
    # closer without changing the measured segment or hiding any extra floors.
    choices = []
    for scale in (1., .64, .55):
        if scale < 1. and (back*scale < .25 or (close and scale < .6)):
            continue
        for j in np.argsort(-scores):
            if abs(directions[j, 2]) > .9999:
                continue
            eye = mid + back * scale * directions[j]
            blocked = crowd(eye)
            choices.append((blocked, -scores[j]+2.*(1.-scale), eye))
        if any(not x[0] for x in choices):
            break
    best = None
    for blocked, _, eye in sorted(choices, key=lambda item: item[:2]):
        visible = np.ones(3, dtype=bool)
        for verts, tris, rot, t, points in rays:
            origin = (eye - t) @ rot
            for k in np.flatnonzero(visible):
                # The endpoint itself is supposed to touch its source mesh.
                if first_hit(origin, points[k] - origin, verts, tris, limit=1. - 1.e-7) is not None:
                    visible[k] = False
        score = int(visible[0]) + int(visible[1]) + .5 * int(visible[2]) - min(1., blocked * .18)
        if best is None or score > best[0]:
            best = score, eye
        if visible.all():
            break
    return best[1], mid, zoom
