"""Resolve permitted resting contacts on a newly imported component map."""
from __future__ import annotations

from operator import index
from typing import Iterable, Mapping

import numpy as np

from ._fabclash import Mesh, Policy, Scene
from .editor import _flat_limit, _is_solid


def _slab(mesh: Mesh) -> bool:
    """Recognise a conservative subset of upright extruded slabs, possibly with holes.

    A single closed shell, two exact Z levels, horizontal caps, and vertical
    sides triangulated along the extrusion edges. Extra rings or bevels need
    separate component data. Connectivity alone cannot distinguish a building
    from a slab, so even matching geometry requires a source declaration.
    """
    if mesh.num_components != 1 or not _is_solid(mesh.diagnose()):
        return False
    vertices, faces = mesh.geometry()
    z = vertices[:, 2]
    if not np.all((z == mesh.lo[2]) | (z == mesh.hi[2])):
        return False
    # Every side triangle has an edge connecting two equal XY positions.
    sides = faces[np.ptp(z[faces], axis=1) > 0]
    xy = vertices[sides, :2]
    vertical = np.all(xy == np.roll(xy, 1, axis=1), axis=2)
    return bool(len(sides) and np.all(np.any(vertical, axis=1)))


def bind_supports(scene: Scene, components: Mapping[str, int], supports: Iterable[tuple[str, str]], *,
                  slab_keys: Iterable[str]) -> tuple[Scene, tuple[tuple[int, int], ...]]:
    """Resolve authorised (upper, slab) source keys against the current live IDs.

    Call on a freshly loaded base scene after any reimport or replacement.
    Components are individual source parts, with no aliases. The importer
    supplies slab_keys from design metadata, separately from the desired pairs.
    The class rule must already allow contact with zero class clearance. Only
    the named pairs waive their individual margins and modelling tolerances.

    Pass both results to Editor(result_scene, supports=result_pairs) for the
    initial scan and exact vertical checks throughout motion. A bare Scene
    does not enforce the plane condition. This check says nothing about
    bearing area, load capacity, or crossing unsupported holes.
    """
    ids = {}
    used = set()
    for key, value in components.items():
        if not isinstance(key, str) or not key or isinstance(value, (bool, np.bool_)):
            raise ValueError("expected a component key and integer instance ID")
        body = index(value)
        if body < 0 or body >= scene.num_instances or not scene.alive(body):
            raise ValueError(f"missing live component: {key}")
        if body in used:
            raise ValueError("component keys must resolve to distinct instances")
        ids[key] = body
        used.add(body)

    slabs = set(slab_keys)
    if not slabs.issubset(ids):
        raise ValueError("missing slab component")
    bound = scene.fork(protect_margins=True)
    verified = set()
    pairs = []
    for upper, lower in supports:
        if upper not in ids or lower not in slabs:
            raise ValueError("support needs a live upper component and a declared slab")
        a, b = ids[upper], ids[lower]
        if a == b or (bound.group_of(a) and bound.group_of(a) == bound.group_of(b)):
            raise ValueError("support needs two different live assemblies")
        gap, policy, _ = bound.class_rule(bound.class_of(a), bound.class_of(b))
        if gap != 0 or policy != Policy.ALLOW_CONTACT or bound.pair_policy(a, b) not in (None, Policy.ALLOW_CONTACT):
            raise ValueError("support conflicts with class or pair policy")
        floor = bound.mesh_of(b)
        if floor not in verified:
            if not _slab(bound.mesh(floor)):
                raise ValueError("expected one horizontal slab component")
            verified.add(floor)
        if _flat_limit(bound, a, bound.transform(a), True) < _flat_limit(bound, b, bound.transform(b), False):
            raise ValueError("initial support plane is penetrated")
        bound.set_pair_policy(a, b, Policy.ALLOW_CONTACT)
        pairs.append((a, b))
    return bound, tuple(pairs)
