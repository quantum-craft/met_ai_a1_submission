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
