"""World-space drag constraints. The grab reference stays fixed for a whole gesture."""
import numpy as np


# Avoid amplifying one pixel into a huge translation when the camera is
# within about three degrees of looking down an axis or along the XY plane.
MIN_SINE = 0.05


def intersect(axis, anchor, origin, direction):
    """Return the constrained world point, or None for an unstable/behind-camera ray.

    The axis is an infinite line: grabbing the tip must allow travel farther
    than the drawn arrow. XY fixes the horizontal plane through the anchor.
    """
    center, eye, ray = (np.asarray(p, dtype=float) for p in (anchor, origin, direction))
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in (center, eye, ray)):
        return None
    norm = np.linalg.norm(ray)
    if not np.isfinite(norm) or norm == 0:
        return None
    ray = ray / norm
    q = eye - center
    if axis == "XY":
        if abs(ray[2]) < MIN_SINE:
            return None
        t = -q[2] / ray[2]
        point = eye + t * ray
        point[2] = center[2]
    else:
        i = ("X", "Y", "Z").index(axis)
        # Minimize distance from eye + t*ray to center + u*axis.
        # Remove the component along the axis before projecting the ray.
        perpendicular = ray.copy()
        perpendicular[i] = 0
        denominator = perpendicular @ perpendicular
        if denominator < MIN_SINE**2:
            return None
        t = -(perpendicular @ q) / denominator
        point = center.copy()
        point[i] = eye[i] + t * ray[i]
    return point if t >= 0 and np.isfinite(point).all() else None
