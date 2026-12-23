"""Procedural triangle meshes (closed, outward oriented, welded) and transform helpers.

Everything is plain NumPy: vertices are float64 arrays of shape (n,3), triangles are
uint32 arrays of shape (m,3) with counter-clockwise winding seen from outside.
"""
from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------------- xforms
def xform(t=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 rigid transform from a translation and roll/pitch/yaw (radians, ZYX order)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def rot_z(angle: float) -> np.ndarray:
    return xform(rpy=(0.0, 0.0, angle))


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    M = np.eye(4)
    M[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return M


def apply(M: np.ndarray, V: np.ndarray) -> np.ndarray:
    return V @ M[:3, :3].T + M[:3, 3]


# ----------------------------------------------------------------------------- meshes
def weld(V: np.ndarray, T: np.ndarray):
    """Merge bit-identical vertices and drop triangles that collapse."""
    U, inv = np.unique(V, axis=0, return_inverse=True)
    T2 = inv.reshape(-1)[T]
    keep = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 2] != T2[:, 0])
    return np.ascontiguousarray(U, dtype=np.float64), np.ascontiguousarray(T2[keep], dtype=np.uint32)


def merge(parts):
    """Concatenate meshes [(V,T), ...] into one (no welding across parts)."""
    Vs, Ts, off = [], [], 0
    for V, T in parts:
        Vs.append(np.asarray(V, dtype=np.float64))
        Ts.append(np.asarray(T, dtype=np.int64) + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Ts).astype(np.uint32)


def moved(mesh, M):
    V, T = mesh
    return apply(M, V), T


def _grid_face(origin, du, dv, nu, nv):
    """(nu x nv) quad grid starting at origin spanning du, dv; CCW w.r.t. du x dv."""
    us = np.arange(nu + 1) / nu
    vs = np.arange(nv + 1) / nv
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    P = origin[None, None, :] + uu[..., None] * du[None, None, :] + vv[..., None] * dv[None, None, :]
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    T = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return P.reshape(-1, 3), T


def box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), subdiv=1):
    """Axis-aligned closed box.  ``subdiv`` splits every face into subdiv x subdiv quads
    (12 * subdiv^2 triangles) so triangle density can be scaled without changing shape."""
    sx, sy, sz = (float(s) for s in size)
    n = (subdiv, subdiv, subdiv) if np.isscalar(subdiv) else tuple(int(s) for s in subdiv)
    lo = np.array([-sx / 2, -sy / 2, -sz / 2])
    ex, ey, ez = np.array([sx, 0, 0.0]), np.array([0, sy, 0.0]), np.array([0, 0, sz])
    faces = [
        (lo, ey, ex, n[1], n[0]),  # z-  (normal -z)
        (lo + ez, ex, ey, n[0], n[1]),  # z+
        (lo, ex, ez, n[0], n[2]),  # y-
        (lo + ey, ez, ex, n[2], n[0]),  # y+
        (lo, ez, ey, n[2], n[1]),  # x-
        (lo + ex, ey, ez, n[1], n[2]),  # x+
    ]
    V, T = merge([_grid_face(o, du, dv, a, b) for o, du, dv, a, b in faces])
    V, T = weld(V, T)
    return V + np.asarray(center, dtype=np.float64), T


def cylinder(radius=0.5, height=1.0, seg=24, stacks=1, center=(0.0, 0.0, 0.0), axis=2):
    """Closed cylinder along ``axis`` (0,1,2), centred."""
    ang = 2 * np.pi * np.arange(seg) / seg
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], -1)
    zs = -height / 2 + height * np.arange(stacks + 1) / stacks
    V = np.concatenate([np.concatenate([ring, np.full((seg, 1), z)], 1) for z in zs])
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, [0, 0, -height / 2], [0, 0, height / 2]])
    T = []
    for s in range(stacks):
        a = s * seg + np.arange(seg)
        b = s * seg + (np.arange(seg) + 1) % seg
        T.append(np.stack([a, b, b + seg], -1))
        T.append(np.stack([a, b + seg, a + seg], -1))
    i = np.arange(seg)
    j = (i + 1) % seg
    T.append(np.stack([np.full(seg, c0), j, i], -1))  # bottom, normal -z
    top = stacks * seg
    T.append(np.stack([np.full(seg, c1), top + i, top + j], -1))  # top, normal +z
    T = np.concatenate(T).astype(np.uint32)
    if axis == 0:
        V = V[:, [2, 0, 1]]
    elif axis == 1:
        V = V[:, [1, 2, 0]]
    return np.ascontiguousarray(V) + np.asarray(center, dtype=np.float64), T


def torus(R=1.0, r=0.3, nu=32, nv=16, center=(0.0, 0.0, 0.0)):
    """Closed torus around the z axis (non-convex, genus 1)."""
    u = 2 * np.pi * np.arange(nu) / nu
    v = 2 * np.pi * np.arange(nv) / nv
    uu, vv = np.meshgrid(u, v, indexing="ij")
    V = np.stack([(R + r * np.cos(vv)) * np.cos(uu), (R + r * np.cos(vv)) * np.sin(uu), r * np.sin(vv)], -1).reshape(-1, 3)
    idx = np.arange(nu * nv).reshape(nu, nv)
    a = idx
    b = np.roll(idx, -1, axis=0)
    c = np.roll(np.roll(idx, -1, axis=0), -1, axis=1)
    d = np.roll(idx, -1, axis=1)
    T = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]).astype(np.uint32)
    return V + np.asarray(center, dtype=np.float64), T


def sphere(radius=1.0, nu=24, nv=12, center=(0.0, 0.0, 0.0)):
    """Closed UV sphere."""
    V = [[0.0, 0.0, radius]]
    for i in range(1, nv):
        th = np.pi * i / nv
        for j in range(nu):
            ph = 2 * np.pi * j / nu
            V.append([radius * np.sin(th) * np.cos(ph), radius * np.sin(th) * np.sin(ph), radius * np.cos(th)])
    V.append([0.0, 0.0, -radius])
    V = np.array(V)
    T = []
    for j in range(nu):
        T.append([0, 1 + j, 1 + (j + 1) % nu])
    for i in range(nv - 2):
        for j in range(nu):
            a = 1 + i * nu + j
            b = 1 + i * nu + (j + 1) % nu
            T.append([a, a + nu, b + nu])
            T.append([a, b + nu, b])
    last = len(V) - 1
    base = 1 + (nv - 2) * nu
    for j in range(nu):
        T.append([last, base + (j + 1) % nu, base + j])
    return V + np.asarray(center, dtype=np.float64), np.array(T, dtype=np.uint32)


def signed_volume(V, T) -> float:
    """Signed volume (positive for outward-oriented closed meshes)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


# ----------------------------------------------------------------------------- building blocks
def yaw4(quarter_turns: int = 0, t=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Rotation about z by a multiple of 90 degrees with *exact* entries (0, +-1), plus a
    translation.  Objects placed with it keep their horizontal faces exactly horizontal,
    which is what makes 'resting on the floor' an exact contact rather than a 1e-16 gap."""
    c, s = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][quarter_turns % 4]
    M = np.eye(4)
    M[0, 0], M[0, 1], M[1, 0], M[1, 1] = c, -s, s, c
    M[:3, 3] = t
    return M


def on_floor(mesh):
    """Shift a mesh so that its lowest point is exactly z = 0."""
    V, T = mesh
    V = np.array(V, dtype=np.float64)
    V[:, 2] -= V[:, 2].min()
    return V, T


def cylinder_between(p0, p1, radius, seg=16):
    """Closed cylinder from p0 to p1 (any direction)."""
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    k = int(np.argmax(np.abs(d)))
    if abs(abs(d[k]) - L) < 1e-12 * L:  # axis-aligned: no trigonometry, exact coordinates
        V, T = cylinder(radius, L, seg=seg, axis=k)
        return V + 0.5 * (p0 + p1), T
    V, T = cylinder(radius, L, seg=seg, axis=2)
    z = d / L
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return V @ np.stack([x, y, z]) + 0.5 * (p0 + p1), T


def pipe_run(points, radius, seg=12):
    """A pipe along a polyline: one cylinder per leg and a sphere at every bend, merged
    into one object.  The parts overlap; that is fine for a solid defined by winding number."""
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    parts = [cylinder_between(a, b, radius, seg) for a, b in zip(pts[:-1], pts[1:])]
    for p in pts[1:-1]:
        parts.append(sphere(radius * 1.02, nu=max(8, seg), nv=max(4, seg // 2), center=p))
    return merge(parts)


def plate_with_holes(x0, x1, y0, y1, z0, z1, holes=(), max_cell=None):
    """Horizontal plate [x0,x1] x [y0,y1] x [z0,z1] with rectangular through-openings
    ``holes`` = [(hx0, hx1, hy0, hy1), ...]: a floor slab with stairwells, shafts, riser
    chases and waffle holes.  One closed, conforming mesh (no T-junctions)."""
    xs = {float(x0), float(x1)}
    ys = {float(y0), float(y1)}
    for hx0, hx1, hy0, hy1 in holes:
        xs.update((float(hx0), float(hx1)))
        ys.update((float(hy0), float(hy1)))
    xs = np.array(sorted(x for x in xs if x0 <= x <= x1))
    ys = np.array(sorted(y for y in ys if y0 <= y <= y1))

    def refine(a):
        if not max_cell:
            return a
        out = [a[0]]
        for lo, hi in zip(a[:-1], a[1:]):
            n = int(np.ceil((hi - lo) / max_cell - 1e-9))
            out.extend(lo + (hi - lo) * np.arange(1, n) / n)
            out.append(hi)
        return np.array(out)

    xs, ys = refine(xs), refine(ys)
    nx, ny = len(xs) - 1, len(ys) - 1
    solid = np.ones((nx, ny), dtype=bool)
    for hx0, hx1, hy0, hy1 in holes:
        i0, i1 = np.searchsorted(xs, [hx0, hx1])
        j0, j1 = np.searchsorted(ys, [hy0, hy1])
        solid[i0:i1, j0:j1] = False
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    npl = (nx + 1) * (ny + 1)
    V = np.concatenate(
        [np.stack([gx, gy, np.full_like(gx, z0)], -1).reshape(-1, 3), np.stack([gx, gy, np.full_like(gx, z1)], -1).reshape(-1, 3)]
    )
    idx = np.arange(npl).reshape(nx + 1, ny + 1)
    ii, jj = np.nonzero(solid)
    a, b, c, d = idx[ii, jj], idx[ii + 1, jj], idx[ii + 1, jj + 1], idx[ii, jj + 1]
    T = [np.stack([a, b, c], -1) + npl, np.stack([a, c, d], -1) + npl, np.stack([a, c, b], -1), np.stack([a, d, c], -1)]
    pad = np.zeros((nx + 2, ny + 2), dtype=bool)
    pad[1:-1, 1:-1] = solid

    def side(mask, e0, e1, outward_first):
        i, j = np.nonzero(solid & ~mask)
        B0, B1 = idx[i + e0[0], j + e0[1]], idx[i + e1[0], j + e1[1]]
        T0, T1 = B0 + npl, B1 + npl
        if outward_first:
            T.extend([np.stack([B0, B1, T1], -1), np.stack([B0, T1, T0], -1)])
        else:
            T.extend([np.stack([B0, T0, T1], -1), np.stack([B0, T1, B1], -1)])

    side(pad[:-2, 1:-1], (0, 0), (0, 1), False)  # -x neighbour missing: face looks towards -x
    side(pad[2:, 1:-1], (1, 0), (1, 1), True)  # +x
    side(pad[1:-1, :-2], (0, 0), (1, 0), True)  # -y
    side(pad[1:-1, 2:], (0, 1), (1, 1), False)  # +y
    T = np.concatenate(T).astype(np.uint32)
    used = np.zeros(len(V), dtype=bool)
    used[T.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    return np.ascontiguousarray(V[used]), remap[T].astype(np.uint32)


def stair_flight(width, run, rise, steps, soffit=0.2):
    """Straight flight climbing along +y from (y=0, z=0) to (y=run, z=rise), as a stack
    of step blocks.  x spans [0, width]."""
    g, r = run / steps, rise / steps
    parts = []
    for i in range(steps):
        zt = rise if i == steps - 1 else (i + 1) * r
        parts.append(box((width, g, zt - (i * r - soffit)), center=(width / 2, (i + 0.5) * g, 0.5 * (zt + i * r - soffit))))
    return merge(parts)


def frame(length, width, height, tiers=2, bays=3, member=0.12):
    """Open steel frame (pipe rack / storage rack): posts along both sides, cross beams
    on ``tiers`` levels.  Spans x in [0,width], y in [0,length], z in [0,height]."""
    parts = []
    ys = np.linspace(member / 2, length - member / 2, bays + 1)
    for y in ys:
        for x in (member / 2, width - member / 2):
            parts.append(box((member, member, height), center=(x, y, height / 2)))
        for t in range(1, tiers + 1):
            z = height * t / tiers - member / 2
            parts.append(box((width, member, member), center=(width / 2, y, z)))
    for x in (member / 2, width - member / 2):  # longitudinal ties at the top
        parts.append(box((member * 0.8, length, member * 0.8), center=(x, length / 2, height - member * 0.4 - 1e-3)))
    return merge(parts)
