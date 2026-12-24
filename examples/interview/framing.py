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


def _region_cameras(points, marker, poses, aspect, fov_ratio, previous, close):
    """Try both sides of the feature. Fit the full box inside the actual Z-up frustum."""
    from itertools import product

    low, high = points.min(0), points.max(0)
    target = .75 * (low + high) / 2 + .25 * marker
    corners = np.array(list(product(*zip(low, high)))) - target
    # A thin exposed strip can sit between two parallel walls. Uniformly
    # spaced azimuths can all miss it. Try the two instance frames as well.
    local = np.array([[1., 0., .38], [-1., 0., .38], [0., 1., .38], [0., -1., .38]])
    local /= np.linalg.norm(local, axis=1, keepdims=True)
    axes = np.vstack([local @ pose[:3, :3].T for pose in poses.values()])
    axes = np.unique(axes[abs(axes[:, 2]) < .9999], axis=0)
    directions = np.vstack((_DIRECTIONS, -_DIRECTIONS, axes, -axes))
    preferred = directions[0] if previous is None else np.asarray(previous) - target
    preferred = preferred / max(1.e-12, np.linalg.norm(preferred))
    if np.linalg.norm(preferred[:2]) > .08:
        directions = np.vstack((preferred, directions))
    right = np.cross([0., 0., 1.], directions)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(directions, right)
    # For every corner, distance must exceed its depth plus room for its
    # horizontal and vertical offsets. Framing only the diagonal can make a
    # thin object unnecessarily small in a wide or narrow viewport.
    fill = .72 if close else .43
    extent = np.maximum(abs(right @ corners.T), abs(up @ corners.T) * aspect)
    extent *= 2. / (fov_ratio * fill)
    depth = directions @ corners.T
    back = np.max(depth + extent, axis=1)
    near = np.max(depth, axis=1) + .25
    # Prefer looking across long features and towards the face of flat ones.
    # The projected area of a box alone can overrate a diagonal needle.
    centered = points - points.mean(axis=0)
    covariance = centered.T @ centered / len(points)
    xx = np.sum((right @ covariance) * right, axis=1)
    yy = np.sum((up @ covariance) * up, axis=1)
    xy = np.sum((up @ covariance) * right, axis=1)
    area = np.sqrt(np.maximum(0., xx * yy - xy * xy))
    quality = (.50 * area / max(area.max(), 1.e-24)
               + .30 * (xx + yy) / max(np.trace(covariance), 1.e-24)
               + .16 * (directions @ preferred) - .18 * abs(directions[:, 2] - .42)
               - .36 * np.clip(-directions[:, 2] / .25, 0., 1.))
    options = []
    for scale in (1., .65):
        distance = np.maximum(back * scale, near)
        # A long lens keeps a tiny region in focus without near clipping.
        # A shorter lens can let us see the same region inside a tight space.
        zoom = np.min((distance[:, None] - depth) / np.maximum(extent, 1.e-24), axis=1)
        for i in range(len(directions)):
            if scale < 1. and (distance[i] >= back[i] or zoom[i] < .45):
                continue
            options.append((quality[i] - (1. - scale), target + distance[i] * directions[i],
                            min(18., float(zoom[i]))))
    return target, sorted(options, key=lambda x: x[0], reverse=True)


def _outside_sources(model, poses, target, options):
    """Reject a camera buried in a source, even if its ray never crosses a surface."""
    eyes = np.array([eye for _, eye, _ in options])
    embedded = np.zeros(len(eyes), dtype=bool)
    for i, pose in poses.items():
        local = (eyes - pose[:3, 3]) @ pose[:3, :3]
        embedded |= model.meshes[model.mesh[i]].winding(local) != 0
    if not embedded.all():
        return [option for i, option in enumerate(options) if not embedded[i]]
    # A small inclusion inside a much larger solid. Back out past both local
    # bounds and compensate with the lens. Do not alter the user's cut.
    exit_scale = np.ones(len(eyes))
    for i, pose in poses.items():
        lo, hi = model.dims(model.mesh_names[model.mesh[i]])
        start = (target - pose[:3, 3]) @ pose[:3, :3]
        rays = (eyes - target) @ pose[:3, :3]
        end = np.where(rays > 0., hi, lo)
        exits = np.divide(end - start, rays, out=np.full_like(rays, np.inf), where=rays != 0.)
        exit_scale = np.maximum(exit_scale, exits.min(axis=1))
    result = []
    for scale, (quality, eye, zoom) in zip(exit_scale, options):
        scale += .15 / np.linalg.norm(eye - target)
        lens = min(18., zoom * scale)
        result.append((quality * lens / (zoom * scale), target + scale * (eye - target), lens))
    return sorted(result, key=lambda x: x[0], reverse=True)


def _region_obstacles(model, poses, row, region, view, only, target, reach):
    """Other intersections are opaque. Pair surfaces allow a faded view through them."""
    boxes, meshes, faded = [], [], []

    def add(vertices, triangles, translucent=False):
        vertices = np.asarray(vertices, dtype=float)
        if len(vertices):
            boxes.append((vertices.min(0), vertices.max(0)))
            meshes.append((vertices, np.asarray(triangles)))
            faded.append(translucent)

    for i, part in enumerate(row["regions"]):
        mesh = part.get("mesh")
        if i != region and mesh:
            add(mesh["vertices_m"], mesh["triangles"])
    if not only:
        for key in ("a", "b"):
            i = row[key]
            if row.get("pair_surfaces"):
                mesh = row["pair_surfaces"][key]
                if not mesh:
                    continue
                vertices, triangles = mesh["vertices_m"], mesh["triangles"]
            else:
                vertices, triangles = model.geometry[model.mesh_names[model.mesh[i]]]
            pose = poses[i]
            add(np.asarray(vertices) @ pose[:3, :3].T + pose[:3, 3], triangles, True)
    # Keep the background test conservative. Distant or currently hidden
    # instances need not take part in the per-direction line-of-sight tests.
    if view is not None and not only and view.background_mode != "isolate":
        near = np.all((view._box_lo <= target + reach) & (view._box_hi >= target - reach), axis=1)
        near[list(poses)] = False
        for i in np.flatnonzero(near):
            if view.visible_body(int(i)):
                boxes.append((view._box_lo[i], view._box_hi[i]))
                meshes.append(None)
                faded.append(view.background_mode == "ghost")
    bounds = np.asarray(boxes).reshape(-1, 2, 3)
    return bounds[:, 0], bounds[:, 1], meshes, faded


def region_frame(model, poses, row, region, *, aspect, fov_ratio, previous=None,
                 close=True, view=None, only=False):
    """Frame a verified component. Return eye, aim, focal multiplier and obstruction hint.

    The interior marker belongs inside the solid. Compare blockers to the
    *nearest selected surface* along its ray, not to the marker itself.
    Visibility is an estimate at a few points, never a change to the evidence.
    """
    from picking import first_hit, segment_candidates

    if not row.get("complete") or not 0 <= region < len(row.get("regions", ())):
        return None
    part = row["regions"][region]
    if not part.get("mesh") or aspect <= 0. or fov_ratio <= 0.:
        return None
    points = np.asarray(part["mesh"]["vertices_m"], dtype=float)
    triangles = np.asarray(part["mesh"]["triangles"])
    marker = np.asarray(part["point_m"], dtype=float)
    target, options = _region_cameras(points, marker, poses, aspect, fov_ratio, previous, close)
    if not only:
        options = _outside_sources(model, poses, target, options)
    reach = max(np.linalg.norm(eye - target) for _, eye, _ in options)
    lo, hi, obstacles, faded = _region_obstacles(model, poses, row, region, view, only, target, reach)
    # Extra rays to actual extremal vertices discourage hiding an entire lobe
    # of a concave intersection even when its labelled point is easy to see.
    extrema = np.unique([points.argmin(axis=0), points.argmax(axis=0)])
    probes = np.vstack((marker, points[extrema]))
    best = None
    for score, eye, zoom in options:
        if best is not None and score <= best[0]:
            break  # further visibility checks can only reduce a candidate's score
        hidden = 0
        for k, point in enumerate(probes):
            ray = point - eye
            hits = segment_candidates(eye, ray, lo, hi, 1.)
            if not len(hits):
                continue
            depth = first_hit(eye, ray, points, triangles, limit=1.)
            limit = (depth if depth is not None else 1.) * (1. - 1.e-7)
            penalty = 0.
            for i in hits:
                mesh = obstacles[i]
                if mesh is None:
                    if not len(segment_candidates(eye, ray, lo[i:i+1], hi[i:i+1], limit)):
                        continue
                elif first_hit(eye, ray, *mesh, limit=limit) is None:
                    continue
                # Prefer crossing just one translucent shell over looking
                # through several layers. Opaque obstacles always cost more.
                penalty = 1. - .5 * (1. - penalty) if faded[i] else 1.
                if penalty == 1.:
                    break
            # A clear marker takes precedence over the conventional view
            # from above. Peripheral rays through faded edges matter less.
            score -= penalty * (5. if k == 0 else .45 if penalty == 1. else .22)
            hidden += (len(probes) if k == 0 else 1) if penalty else 0
            if best is not None and score <= best[0]:
                break
        if best is None or score > best[0]:
            best = score, eye, zoom, hidden * 2 >= len(probes)
    return best[1], target, best[2], best[3]
