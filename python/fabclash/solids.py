"""Boolean measurements of explicitly validated solids. No attempt to heal input.

Assets live in mesh coordinates. The intersection lives in A's coordinates, and
only the output vertices and accepted witnesses are moved to the world frame.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import _fabclash as native
from .audit import _world_bounds


class Unresolved(ValueError):
    """No defensible numeric result for this operation."""


@lru_cache(maxsize=1)
def _backend():
    # Import lazily: the editing and distance-only paths also run in Kit.
    try:
        import manifold3d as md
    except (ImportError, OSError) as exc:
        raise Unresolved("manifold3d_unavailable") from exc
    if not hasattr(md, "Mesh64"):
        raise Unresolved("mesh64_unavailable")
    return md


def _checked(solid):
    if solid.status() != _backend().Error.NoError:
        raise Unresolved("boolean_" + solid.status().name)
    return solid


def _positive(solid):
    v = float(_checked(solid).volume())
    if not math.isfinite(v) or v <= 0:
        raise Unresolved("nonpositive_or_nonfinite_volume")
    return v


def _mesh(solid):
    data = _checked(solid).to_mesh64()
    v, t = data.vert_properties[:, :3], data.tri_verts
    if not len(t) or not np.isfinite(v).all() or t.max() >= len(v):
        raise Unresolved("invalid_boolean_mesh")
    return v, t


def solid_asset(snapshot, mesh_id):
    """Validate and union once per unique asset, never once per placement."""
    md = _backend()
    mesh = snapshot._scene.mesh(mesh_id)
    cache = snapshot._solid_cache
    if mesh in cache:
        return cache[mesh]
    vt = snapshot._sources.get(mesh_id)
    v, t = mesh.geometry() if vt is None else vt
    obj = _checked(md.Manifold(md.Mesh64(np.require(v, np.float64, ["C", "W"]),
                                         np.ascontiguousarray(t, np.uint64))))
    shells = obj.decompose()
    if not shells or (len(shells) != 1 and mesh_id not in snapshot._assemblies):
        raise Unresolved("ambiguous_components")
    volumes = [_positive(p) for p in shells]
    if len(shells) > 1:
        obj = _checked(md.Manifold.batch_boolean(shells, md.OpType.Add))
    total = _positive(obj)
    if not max(volumes) * (1 - 1e-9) <= total <= math.fsum(volumes) * (1 + 1e-9):
        raise Unresolved("union_bounds")
    cache[mesh] = obj
    return obj


def boundary(snapshot, mesh_id):
    if mesh_id not in snapshot._assemblies:
        return snapshot._scene.mesh(mesh_id)
    key = ("boundary", snapshot._scene.mesh(mesh_id))
    if key not in snapshot._solid_cache:
        mesh = native.Mesh(*_mesh(solid_asset(snapshot, mesh_id)))
        if not mesh.closed:
            raise Unresolved("invalid_union_boundary")
        snapshot._solid_cache[key] = mesh
    return snapshot._solid_cache[key]


def _relative(x, y):
    r = np.eye(3) if np.array_equal(x[:3, :3], y[:3, :3]) else x[:3, :3].T @ y[:3, :3]
    return np.column_stack((r, x[:3, :3].T @ (y[:3, 3] - x[:3, 3])))


def _world(v, x):
    return v @ x[:3, :3].T + x[:3, 3]


def _bounds(v):
    lo, hi = v.min(0), v.max(0)
    if not np.isfinite([lo, hi, hi - lo]).all() or np.any(hi <= lo):
        raise Unresolved("unrepresentable_bounds")
    return dict(region_box_m=[lo.tolist(), hi.tolist()], region_size_m=(hi - lo).tolist())


def _inside(part, v, t, source, guard):
    """A concave region can miss its own box centre. Try inward face offsets.

    Verify the rounded world point against this particular region and BOTH
    original solids. Raw positive parts may have internal faces, so their
    distances can only reduce the usable radius. Keep the best accepted point.
    """
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(n, axis=1)
    k = np.argsort(-lengths, kind="stable")[:12]
    k = k[lengths[k] > 0]
    if not len(k):
        raise Unresolved("degenerate_region")
    mid = (v.min(0) + v.max(0)) * .5
    scale = float(np.ptp(v, axis=0).min())
    c, n = tri[k].mean(1), n[k] / lengths[k, None]
    points = np.vstack([mid] + [c - n * (scale * step) for step in
                                 (.25, .05, .005, .0005, .00005, .000005, .0000005)])
    world = _world(points, source[0][1])
    radius = np.full(len(points), np.inf)
    for mesh, pose in ((part, source[0][1]), *source):
        local = (world - pose[:3, 3]) @ pose[:3, :3]
        d = mesh.point_distance(local)
        radius = np.minimum(radius, np.where(mesh.winding(local) > 0, d, -1.))
    idx = int(np.argmax(radius))
    if not np.isfinite(radius[idx]) or radius[idx] <= guard:
        raise Unresolved("no_verified_interior")
    return dict(point_kind="interior", point_m=world[idx].tolist(),
                inscribed_diameter_lb_m=2 * float(radius[idx] - guard))


def _outer_surface(body, cutter, total):
    """Local drawing mesh of the portion of body outside the measured overlap.

    A difference also creates faces from the cutter. Exclude those cap faces
    by source ID, or they would coincide with the red intersection again.
    """
    if body.original_id() == cutter.original_id():
        raise Unresolved("display_face_provenance")
    diff = _checked(body - cutter)
    if not math.isclose(diff.volume() + total, body.volume(), rel_tol=1e-9, abs_tol=1e-12):
        raise Unresolved("display_difference_volume")
    if diff.is_empty():
        return None
    data = diff.to_mesh64()
    runs, offsets = np.asarray(data.run_original_id), np.asarray(data.run_index)
    if (len(offsets) != len(runs) + 1 or np.any(offsets % 3) or offsets[0] != 0
            or offsets[-1] != 3 * len(data.tri_verts)
            or not np.isin(runs, [body.original_id(), cutter.original_id()]).all()):
        raise Unresolved("display_face_provenance")
    keep = np.repeat(runs == body.original_id(), np.diff(offsets.astype(np.int64)) // 3)
    if not keep.any():
        raise Unresolved("no_exterior_faces")
    faces = np.asarray(data.tri_verts)[keep]
    ids, remap = np.unique(faces.ravel(), return_inverse=True)
    vertices = np.asarray(data.vert_properties)[ids, :3]
    if not np.isfinite(vertices).all():
        raise Unresolved("invalid_display_vertex")
    return dict(vertices_m=vertices.tolist(), triangles=remap.reshape(-1, 3).tolist())


def _drawing(result, regions, u, v, x, y):
    # A contiguous range of faces per sorted shell is also an unambiguous
    # USD material subset. No spatial tests or guessed shell ownership.
    if len(regions) == 1:
        result["intersection_mesh"] = regions[0]["mesh"]
    else:
        vertices, faces = [], []
        for region in regions:
            mesh = region["mesh"]
            faces.extend((np.asarray(mesh["triangles"]) + len(vertices)).tolist())
            vertices.extend(mesh["vertices_m"])
        result["intersection_mesh"] = dict(vertices_m=vertices, triangles=faces)
    try:
        # Give repeated instances of the same asset distinct provenance.
        # Both output surfaces use their own instance's local coordinates.
        total = result["overlap_m3"]
        result["pair_surfaces"] = dict(
            a=_outer_surface(u.as_original(), v.transform(_relative(x, y)).as_original(), total),
            b=_outer_surface(v.as_original(), u.transform(_relative(y, x)).as_original(), total))
    except (AttributeError, TypeError, ValueError, RuntimeError, IndexError, OverflowError):
        # This optional display optimization must never revise the result.
        # Revert to the two unmodified inputs when provenance is unavailable.
        result["display_issue"] = "original_surfaces"


def intersection(snapshot, a, b, *, include_mesh=False):
    """Return a measured positive intersection or a successful empty result.

    A failed or unresolved operation raises Unresolved; it never returns a zero.
    The caller checks the result against distance and classification evidence.
    """
    s = snapshot._scene
    if a in snapshot._issues or b in snapshot._issues:
        raise Unresolved("invalid_or_ambiguous_solid")
    if a in snapshot._surfaces or b in snapshot._surfaces:
        raise Unresolved("surface_only")
    source = [(s.mesh(s.mesh_of(i)), s.transform(i)) for i in (a, b)]
    x, y = source[0][1], source[1][1]
    u, v = (solid_asset(snapshot, s.mesh_of(i)) for i in (a, b))
    placed = _checked(v.transform(_relative(x, y)))
    hit = _checked(u ^ placed)
    scale = max(1., *(mesh.max_abs + np.abs(pose[:3, 3]).max() for mesh, pose in source))
    guard = 128 * math.ulp(scale)
    if hit.is_empty():
        if hit.volume() != 0:
            raise Unresolved("inconsistent_empty_volume")
        # At a nearly flush boundary the Boolean kernel can snap a sliver
        # away. Keep an independent, outward-rounded bound on its full volume.
        lo, hi = _world_bounds(s, [a, b])
        width = hi.min(0) - lo.max(0)
        if 0 < width.min() <= guard:
            upper = 1.
            for w in np.nextafter(width, np.inf):
                upper = math.nextafter(upper * w, math.inf)
            return dict(overlap_m3=None, regions=[], volume_issue="subresolution_overlap",
                        volume_upper_m3=upper, resolution_guard_m=guard, boolean_volume_m3=0.)
        return dict(overlap_m3=0., regions=[])
    total = _positive(hit)
    if total > min(u.volume(), v.volume()) * (1 + 1e-9):
        raise Unresolved("intersection_bounds")
    vertices, _ = _mesh(hit)
    world = _world(vertices, x)
    result = dict(overlap_m3=total, regions=[], **_bounds(world))
    regions = []
    parts = hit.decompose()
    # Decomposition separates shells, including inner (negative) cavity walls.
    # A signed total can still be meaningful when we cannot assign the walls.
    if any(_checked(p).volume() < 0 for p in parts):
        result["region_issue"] = "unassigned_cavity"
        return result
    for shell in parts:
        size = _positive(shell)
        vv, tt = _mesh(shell)
        part = native.Mesh(vv, tt)
        if not part.closed:
            raise Unresolved("open_boolean_region")
        xyz = _world(vv, x)
        region = dict(overlap_m3=size, **_bounds(xyz), **_inside(part, vv, tt, source, guard))
        if include_mesh:
            region["mesh"] = dict(vertices_m=xyz.tolist(), triangles=tt.tolist())
        regions.append(region)
    if not regions or not math.isclose(math.fsum(r["overlap_m3"] for r in regions),
                                       total, rel_tol=1e-9, abs_tol=1e-12):
        raise Unresolved("region_volume_mismatch")
    regions.sort(key=lambda r: (-r["overlap_m3"], r["point_m"]))
    for i, row in enumerate(regions):
        row["region_id"] = i
    if include_mesh:
        _drawing(result, regions, u, v, x, y)
    result.update(regions=regions, point_kind="interior", point_m=regions[0]["point_m"],
                  inscribed_diameter_lb_m=regions[0]["inscribed_diameter_lb_m"])
    return result
