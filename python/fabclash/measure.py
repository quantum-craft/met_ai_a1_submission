"""Fixed-version, metre-based measurements, independent of the edit and render loops.

Capture once per committed revision.  A Scene passed directly must not be mutated
during capture.  Editor captures under its lock.  Reports contain JSON values only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import count
from operator import index
from types import MappingProxyType

import numpy as np

from . import _fabclash as native
from .editor import Editor, _is_solid

_EPOCHS = count(1)
_EPS = np.finfo(float).eps.item()


def _id(scene, value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("expected an integer instance ID")
    i = index(value)
    if not 0 <= i < scene.num_instances or not scene.alive(i):
        raise ValueError(f"unknown or removed instance {i}")
    return i


def _number(x, label, *, positive=False):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{label} must be a number in metres")
    x = float(x)
    if not math.isfinite(x) or x < 0 or (positive and x == 0):
        raise ValueError(f"invalid {label}")
    return x


def _verified_parts(mesh, source=None):
    """Only for assets explicitly declared as a union of positive parts.

    Prefer pre-weld topology for parts sharing a vertex or edge. It must
    describe the exact input triangles. Validate each shell independently.
    """
    vertices, faces = mesh.geometry()
    if source is not None:
        v, f = source
        if not np.array_equal(v[f], vertices[faces]):
            return False
        vertices, faces = v, f
    roots = np.arange(len(vertices))
    while True:
        old = roots.copy()
        group = old[faces].min(axis=1)
        for axis in range(3):
            np.minimum.at(roots, faces[:, axis], group)
        roots = roots[roots]
        if np.array_equal(old, roots):
            break
    groups = roots[faces[:, 0]]
    unique = np.unique(groups)
    if source is None and len(unique) != mesh.num_components:
        return False
    for root in unique:
        ids, local = np.unique(faces[groups == root], return_inverse=True)
        diag = native.Mesh(vertices[ids], local.reshape(-1, 3)).diagnose()
        if not _is_solid(diag) or diag["components"] != 1:
            return False
    return True


@dataclass(frozen=True, slots=True)
class MeasurementSnapshot:
    """The native copy and copied options are private. Do not edit them between queries."""
    _scene: native.Scene
    _opts: native.Options
    _issues: MappingProxyType
    _surfaces: frozenset
    _assemblies: frozenset
    _supports: frozenset
    _names: tuple
    _floors: tuple
    scene_id: str
    epoch: int
    revision: int
    _sources: MappingProxyType = field(repr=False)
    # Only immutable local-space assets are shared by proposal snapshots.
    _solid_cache: dict = field(default_factory=dict, compare=False, repr=False)
    _pose_kind: str = "committed"
    _target_id: str | None = None
    _t: float | None = None

    def is_current(self, editor: Editor) -> bool:
        return self.epoch == editor.epoch and self.revision == editor.revision

    def context(self):
        return dict(scene_id=self.scene_id, epoch=self.epoch, revision=self.revision,
                    pose_kind=self._pose_kind, target_id=self._target_id, t=self._t,
                    frame="world", unit="m")

    def labels(self, a, b):
        return dict(a=a, b=b, name_a=self._names[a], name_b=self._names[b],
                    floor_a=self._floors[a], floor_b=self._floors[b],
                    class_a=self._scene.class_of(a), class_b=self._scene.class_of(b))

    def asset_issues(self, ids=None):
        """Collect diagnostics once per mesh, even for assets with no candidate."""
        groups = {}
        for i in (self._issues if ids is None else ids):
            if i in self._issues:
                m = self._scene.mesh_of(i)
                if m not in groups:
                    groups[m] = dict(mesh=m, purpose="solid", ids=[], diagnostic=dict(self._issues[i]))
                groups[m]["ids"].append(i)
        return list(groups.values())


def measurement_snapshot(source, *, scene_id="scene", options=None, model=None,
                         strict=True, surface_ids=(), assembly_meshes=(), unit="m") -> MeasurementSnapshot:
    """Take a protected snapshot. Set strict=False only for explicitly partial reports.

    surface_ids names instances whose intended meaning is a sheet, not a solid.
    assembly_meshes names mesh IDs known to be unions of positive solids. Only
    disjoint-box distance queries can skip the union in measure_clearance.
    A model provides names, floor labels and pre-weld connectivity, never poses or rules.
    """
    if unit != "m":
        raise ValueError("convert mesh coordinates, placements and rules to metres before capture")
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("expected a scene identifier")
    if not isinstance(strict, bool):
        raise TypeError("strict must be True or False")
    if isinstance(source, Editor):
        if options is not None:
            raise ValueError("Editor measurements use the committed options")
        state = source.measurement_inputs()
        s, opts = state.scene, state.options
        epoch, revision = state.epoch, state.revision
        supports = frozenset(tuple(sorted(pair)) for pair in state.supports)
    elif isinstance(source, native.Scene):
        s = source.fork(protect_margins=True)
        opts = native.Options() if options is None else options.copy()
        # Standalone captures have no shared editor lifecycle.
        epoch, revision, supports = -next(_EPOCHS), 0, frozenset()
    else:
        raise TypeError("expected a Scene or Editor")
    for field in ("eps_touch", "eps_clear", "eps_depth", "cache_margin"):
        _number(getattr(opts, field), field)
    if opts.threads < 0:
        raise ValueError("negative thread count")
    surfaces = frozenset(_id(s, i) for i in surface_ids)
    parts = set()
    for k in assembly_meshes:
        if isinstance(k, (bool, np.bool_)) or not 0 <= index(k) < s.num_meshes:
            raise ValueError("unknown assembly mesh")
        parts.add(index(k))
    assemblies = set()
    n = s.num_instances
    if model is not None and (len(model) != n or len(model.meshes) != s.num_meshes
                              or any(s.mesh(k) is not mesh for k, mesh in enumerate(model.meshes))):
        raise ValueError("model assets do not match the snapshot")
    reports, issues, sources = {}, {}, {}
    for i in range(n):
        if not s.alive(i):
            continue
        mesh = s.mesh_of(i)
        if model is not None and (model.mesh[i] != mesh or model.cls[i] != s.class_of(i)):
            raise ValueError(f"model instance {i} does not match the snapshot")
        if i in surfaces:
            continue
        if mesh not in reports:
            diag = s.mesh(mesh).diagnose()
            # Separate shells require source semantics (e.g. cavity versus solid
            # assembly). Never fill such a cavity by taking absolute shell volumes.
            valid = _is_solid(diag) and diag["components"] == 1
            source = getattr(model, "_unwelded", {}).get(mesh)
            if mesh in parts and not valid and _verified_parts(s.mesh(mesh), source):
                assemblies.add(mesh)
                if source is not None:
                    sources[mesh] = tuple(x.copy() for x in source)
                    for arr in sources[mesh]:
                        arr.flags.writeable = False
                valid = True
            reports[mesh] = None if valid else MappingProxyType(diag)
        if reports[mesh] is not None:
            if strict:
                raise ValueError(f"instance {i}, asset {mesh}: invalid or ambiguous solid")
            issues[i] = reports[mesh]
    names = tuple(map(str, model.tag)) if model is not None else (None,) * n
    floors = tuple(int(k) if k >= 0 else None for k in model.floor) if model is not None else (None,) * n
    return MeasurementSnapshot(s, opts, MappingProxyType(issues), surfaces, frozenset(assemblies), supports,
                               names, floors, scene_id, epoch, revision, MappingProxyType(sources))


def _interval(q):
    """Return (interval, witness failure). An interval alone does not validate points."""
    if q["incomplete"]:
        return None, "visit_budget"
    if q["ta"] < 0 or q["tb"] < 0:
        return None, "missing_witness"
    span, err = q["witness_m"], q["surface_error_m"]
    world = math.dist(q["pa"], q["pb"])
    if not all(math.isfinite(x) and x >= 0 for x in
               (q["lower"], span, world, err, q["scale_m"], q["world_scale_m"])):
        return None, "nonfinite_witness"
    # Use the same scale factor as pair_slack for relative frame arithmetic.
    # World reconstruction also sees the ulp of the large common translation.
    # These engineering guards do not account for survey/tessellation errors.
    local_guard = 64 * _EPS * q["scale_m"]
    guard = local_guard + 8 * math.ulp(q["world_scale_m"])
    if abs(world - span) > guard:
        return None, "off_surface_witness"
    lo = max(0., q["lower"] - guard)
    hi = max(span, world) + 2 * err + guard
    if lo > hi or not math.isfinite(hi):
        return None, "inconsistent_bounds"
    # Each candidate is within err of its own triangle, so the two
    # projections bound the gap by span + 2*err even when the candidate
    # positions themselves are too inaccurate to publish.
    return (lo, hi), "off_surface_witness" if err > local_guard else None


def _solid_relation(s, a, b, lo, hi, opts):
    """Component tests require positive surface separation. Touching is different."""
    if hi <= opts.eps_touch:
        hard, _, _ = native.penetration_exceeds(
            s.mesh(s.mesh_of(a)), s.transform(a), s.mesh(s.mesh_of(b)), s.transform(b),
            opts.eps_touch, opts.eps_depth)
        return ("hard" if hard else "contact"), None
    if lo <= opts.eps_touch:
        return "unknown", "touch_boundary"
    amin, amax = s.world_box(a)
    bmin, bmax = s.world_box(b)
    if any(amax < bmin) or any(bmax < amin):
        return "separated", None
    ma, mb = s.mesh(s.mesh_of(a)), s.mesh(s.mesh_of(b))
    xa, xb = s.transform(a), s.transform(b)
    ab = native.contains_component(ma, xa, mb, xb)
    ba = native.contains_component(mb, xb, ma, xa)
    if ab == 1 or ba == 1:
        return "contained", "a_contains_b" if ab == 1 else "b_contains_a"
    return ("unknown", "containment_unresolved") if min(ab, ba) < 0 else ("separated", None)


def measure_clearance(snapshot, a, b, *, abs_tol_m=1e-9, max_visits=0):
    """Strict FP64 surface query. No sweep, scene edit, full check or hidden retry."""
    s, opts = snapshot._scene, snapshot._opts
    a, b = _id(s, a), _id(s, b)
    if a == b:
        raise ValueError("two distinct objects required")
    tol = _number(abs_tol_m, "abs_tol_m", positive=True)
    if isinstance(max_visits, (bool, np.bool_)) or not 0 <= index(max_visits) < 2**32:
        raise ValueError("invalid visit budget")
    rule = s.rule_for(a, b)
    required, policy = rule if rule is not None else (None, None)
    support = tuple(sorted((a, b))) in snapshot._supports
    if support:
        # Only Editor-validated, zero-margin pairs are eligible. The raw public
        # rule may still be CHECK when the support came from a grid file.
        policy = native.Policy.ALLOW_CONTACT
    threshold = None if rule is None else max(opts.eps_touch, required - opts.eps_clear)
    issues = snapshot.asset_issues([a, b])
    sheet = a in snapshot._surfaces or b in snapshot._surfaces
    assembly = s.mesh_of(a) in snapshot._assemblies or s.mesh_of(b) in snapshot._assemblies
    ta, tb = s.tolerance(a), s.tolerance(b)
    design = None if rule is None else (max(0., required - ta - tb) if policy == native.Policy.CHECK else 0.)
    r = dict(**snapshot.context(), **snapshot.labels(a, b), scope="pair", abs_tol_m=tol,
             policy=policy.name if policy is not None else "NOT_APPLICABLE",
             support=support,
             surface_only=sheet, assembly=assembly, asset_issues=issues, method="fp64_bvh",
             required_m=required, design_m=design, threshold_m=threshold,
             tolerances=dict(model_a_m=ta, model_b_m=tb, touch_m=opts.eps_touch,
                             clear_m=opts.eps_clear, depth_m=opts.eps_depth),
             complete=False, verdict="REVIEW", geometry="unknown", reason=None,
             quality="unresolved", point_kind="unavailable", pa_m=None, pb_m=None,
             ta=None, tb=None, lower_m=None, upper_m=None, surface_gap_m=None,
             margin_m=None, margin_interval_m=None, shortfall_m=None, shortfall_interval_m=None,
             at_design_boundary=False, contains=None, overlap_m3=None, retries=0)
    q = s.measure_pair(a, b, index(max_visits))
    r.update(visits=q["visits"], tri_tests=q["tri_tests"], exact=q["exact"])
    bounds, failure = _interval(q)
    if failure:
        # An internal assembly face need not belong to the exterior union.
        if bounds is not None and not assembly:
            r.update(lower_m=bounds[0], upper_m=bounds[1], quality="bounded")
        r["reason"] = failure
        return r
    lo, hi = bounds
    r.update(lower_m=lo, upper_m=hi, ta=q["ta"], tb=q["tb"],
             pa_m=list(map(float, q["pa"])), pb_m=list(map(float, q["pb"])),
             point_kind="provisional", quality="bounded")
    if hi - lo > tol:
        r["reason"] = "width_exceeds_tolerance"
        return r
    if assembly:
        # With disjoint boxes the shortest segment reaches the exterior of both
        # unions. An internal face cannot win: the segment must exit its union first.
        la, ha = s.world_box(a)
        lb, hb = s.world_box(b)
        if not (any(ha < lb) or any(hb < la)):
            r["reason"] = "assembly_union_required"
            return r
    r.update(point_kind="surface_pair", surface_gap_m=q["witness_m"], quality="measured")
    if sheet or issues:
        geom = "contact" if hi <= opts.eps_touch else "separated" if lo > opts.eps_touch else "unknown"
        why = "touch_boundary" if geom == "unknown" else None
    else:
        geom, why = _solid_relation(s, a, b, lo, hi, opts)
    r["geometry"] = geom
    if geom == "contained":
        r["contains"] = why
    if issues:
        r.update(geometry="surface_" + geom, reason="invalid_or_ambiguous_solid")
        return r
    if geom == "unknown":
        r["reason"] = why
        return r
    if policy is None:
        r.update(verdict="NOT_APPLICABLE", reason="excluded_pair", complete=True)
        return r
    if geom in ("hard", "contained"):
        r.update(verdict="BLOCKED", reason="overlap_measure_pending")
        return r
    if geom == "contact":
        if sheet:
            allowed = policy == native.Policy.ALLOW_CONTACT
            r.update(verdict="CLEAR" if allowed else "BLOCKED", reason="sheet_contact", complete=True)
            return r
        if r["support"] and policy == native.Policy.ALLOW_CONTACT:
            # Editor validated the horizontal plane at this revision.
            r.update(verdict="CLEAR", reason="authorised_support", complete=True)
            return r
        # The finite contact band does not prove zero overlap volume.
        blocked = policy == native.Policy.CHECK
        r.update(verdict="BLOCKED" if blocked else "REVIEW",
                 reason="contact_band" if blocked else "penetration_not_excluded")
        return r
    r.update(margin_interval_m=[lo-required, hi-required],
             shortfall_interval_m=[max(0., required-hi), max(0., required-lo)],
             at_design_boundary=lo <= required <= hi)
    if lo <= threshold < hi:
        r["reason"] = "policy_boundary"
        return r
    margin = 0. if r["at_design_boundary"] else q["witness_m"] - required
    r.update(complete=True, margin_m=margin, shortfall_m=max(0., -margin),
             verdict="CLEAR" if lo > threshold else "BLOCKED",
             reason="meets_policy" if lo > threshold else "insufficient_clearance")
    return r
