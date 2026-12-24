"""Per-pair location and magnitude for a single measurement snapshot.

Three separate questions: what the policy scanner reported, what the two
solid sets share, and whether every requested measurement could be completed.
"""
from __future__ import annotations

import math
from concurrent.futures import CancelledError
from fractions import Fraction
from time import perf_counter

import numpy as np

from . import _fabclash as native, fab, solids
from .audit import volume_candidates
from .measure import _interval, measure_clearance
from .reports import EQUIPMENT, _inventory


def _review(row, reason):
    row.update(complete=False, verdict="REVIEW", quality="unresolved", reason=reason)
    return row


def _source_face(scene, i, point):
    """Find a supporting input face at an exterior point after remeshing."""
    x = scene.transform(i)
    p = (point - x[:3, 3]) @ x[:3, :3]
    mesh = scene.mesh(scene.mesh_of(i))
    v, f = mesh.geometry()
    tri = v[f]
    tol = 128 * math.ulp(max(1., mesh.max_abs, np.abs(x[:3, 3]).max()))
    candidates = np.all((p >= tri.min(1) - tol) & (p <= tri.max(1) + tol), axis=1)
    for face in np.flatnonzero(candidates):
        a, b, c = tri[face]
        basis = np.stack([b - a, c - a], axis=1)
        uv, _, rank, _ = np.linalg.lstsq(basis, p - a, rcond=None)
        weights = np.maximum([1 - uv.sum(), *uv], 0.)
        projected = weights @ tri[face] / weights.sum()
        if rank == 2 and math.dist(projected, p) <= tol:
            return int(face)
    return None


def _union_gap(sn, row):
    """Query only the exterior triangles; the union has new triangle indices."""
    s, pair = sn._scene, native.Scene()
    for i in (row["a"], row["b"]):
        mid = s.mesh_of(i)
        pair.add_instance(pair.add_mesh(solids.boundary(sn, mid)), s.transform(i))
    q = pair.measure_pair(0, 1)
    bounds, failure = _interval(q)
    if failure == "off_surface_witness":
        row["retries"] += 1
        q = _reversed(pair, 0, 1)
        bounds, failure = _interval(q)
    if failure:
        raise solids.Unresolved(failure)
    lo, hi = bounds
    if hi - lo > row["abs_tol_m"]:
        raise solids.Unresolved("width_exceeds_tolerance")
    row.update(lower_m=lo, upper_m=hi, surface_gap_m=q["witness_m"],
               ta=_source_face(s, row["a"], q["pa"]), tb=_source_face(s, row["b"], q["pb"]),
               pa_m=q["pa"].tolist(), pb_m=q["pb"].tolist(),
               point_kind="surface_pair", quality="measured", exact=q["exact"],
               visits=q["visits"], tri_tests=q["tri_tests"], reason=None,
               method="union_boundary_fp64_bvh")


def _reversed(scene, a, b):
    """The other local frame can furnish a different, verifiable surface point."""
    q = scene.measure_pair(b, a)
    q["pa"], q["pb"] = q["pb"], q["pa"]
    q["ta"], q["tb"] = q["tb"], q["ta"]
    return q


def _containment(sn, a, b):
    """With strictly separated boundaries, a sample identifies each shell's side."""
    s = sn._scene
    result = {}
    for i, j, key in ((a, b, "a_in_b"), (b, a, "b_in_a")):
        mi, mj = s.mesh_of(i), s.mesh_of(j)
        shells = solids.solid_asset(sn, mi).decompose()
        if any(p.volume() <= 0 for p in shells):
            raise solids.Unresolved("ambiguous_nested_shell")
        xf = solids._relative(s.transform(j), s.transform(i))
        points = np.array([solids._mesh(p)[0][0] for p in shells])
        inside = solids.boundary(sn, mj).winding(points @ xf[:, :3].T + xf[:, 3])
        if np.any(inside < 0):
            raise solids.Unresolved("containment_unresolved")
        result[key] = np.flatnonzero(inside > 0).tolist()
    ab, ba = bool(result["a_in_b"]), bool(result["b_in_a"])
    if not (ab or ba):
        raise solids.Unresolved("containment_inconsistent")
    return ("mutual_components" if ab and ba else "b_contains_a" if ab else "a_contains_b"), result


def _boxes_cannot_overlap(scene, a, b):
    """Refine the outward-rounded box test for a sub-resolution contact only.

    Compare the *input* binary64 box extrema under each rigid transform
    exactly. Rounding both projected planes to the same world coordinate
    could otherwise hide a real one-ulp penetration.
    """
    def project(i, axis):
        mesh = scene.mesh(scene.mesh_of(i))
        row = scene.transform(i)[axis]
        low = high = Fraction(row[3])
        for coeff, left, right in zip(row[:3], mesh.lo, mesh.hi):
            if coeff:
                x, y = Fraction(coeff) * Fraction(left), Fraction(coeff) * Fraction(right)
                low += min(x, y)
                high += max(x, y)
        return low, high

    for axis in range(3):
        al, ah = project(a, axis)
        bl, bh = project(b, axis)
        if ah <= bl or bh <= al:
            return True
    return False


def _empty(row):
    """An empty Boolean has to agree with the non-volumetric evidence."""
    if row["status"] in ("hard", "contained") or row["geometry"] in ("hard", "contained"):
        row["overlap_m3"] = None
        return _review(row, "empty_boolean_conflicts_with_penetration")
    lo, hi, gap = row["lower_m"], row["upper_m"], row["surface_gap_m"]
    if gap is None:
        return _review(row, row["reason"] or "unresolved_gap")
    touch = row["tolerances"]["touch_m"]
    if lo <= touch < hi:
        return _review(row, "touch_boundary")
    contact = hi <= touch
    row.update(geometry="contact" if contact else "separated", quality="measured",
               point_kind="surface_pair")
    if contact and gap == 0:
        row.update(point_kind="contact", point_m=row["pa_m"])
    required = row["required_m"]
    if required is None:
        row.update(verdict="NOT_APPLICABLE", reason="excluded_pair", complete=True)
        return row
    margin = 0. if lo <= required <= hi else gap - required
    row.update(margin_m=margin, margin_interval_m=[lo-required, hi-required],
               at_design_boundary=lo <= required <= hi,
               shortfall_m=max(0., -margin),
               shortfall_interval_m=[max(0., required-hi), max(0., required-lo)])
    if not contact and lo <= row["threshold_m"] < hi:
        return _review(row, "policy_boundary")
    blocked = row["policy"] == "CHECK" if contact else hi <= row["threshold_m"]
    row.update(verdict="BLOCKED" if blocked else "CLEAR", complete=True,
               reason=("prohibited_contact" if blocked else "permitted_contact") if contact
               else ("insufficient_clearance" if blocked else "meets_policy"))
    return row


def _detail(sn, a, b, status, *, include_mesh=False, abs_tol_m=1e-9, max_visits=0, audit=False):
    row = measure_clearance(sn, a, b, abs_tol_m=abs_tol_m, max_visits=max_visits)
    a, b = row["a"], row["b"]
    zone = fab.ACCESS in (row["class_a"], row["class_b"])
    row.update(status=status, part_a=None, part_b=None, point_m=None,
               component_ids=None, regions=[], region_box_m=None, region_size_m=None,
               inscribed_diameter_lb_m=None, volume_method=None,
               quantity="reserved_space" if zone else "material")
    if row["surface_only"] or row["asset_issues"]:
        return row
    # A witness on an internal assembly face may fail its residual check.
    # Retry on the actual exterior, without relaxing the precision budget.
    refine = row["assembly"] and row["reason"] in ("assembly_union_required", "off_surface_witness")
    if row["surface_gap_m"] is None and not refine and row["reason"] != "off_surface_witness":
        return row
    try:
        if refine:
            row.update(retries=1, initial_reason=row["reason"])
            try:
                _union_gap(sn, row)
            except solids.Unresolved as exc:
                if str(exc) != "off_surface_witness":
                    raise
                row.update(reason="off_surface_witness", lower_m=None, upper_m=None,
                           ta=None, tb=None, pa_m=None, pb_m=None, point_kind="unavailable")
        if row["reason"] == "off_surface_witness" and not refine and not max_visits:
            q = _reversed(sn._scene, a, b)
            bounds, failure = _interval(q)
            row.update(retries=1, initial_reason=row["reason"])
            if not failure and bounds[1] - bounds[0] <= abs_tol_m:
                row.update(lower_m=bounds[0], upper_m=bounds[1], surface_gap_m=q["witness_m"],
                           ta=q["ta"], tb=q["tb"], pa_m=q["pa"].tolist(), pb_m=q["pb"].tolist(),
                           point_kind="surface_pair", quality="measured", exact=q["exact"],
                           visits=q["visits"], tri_tests=q["tri_tests"], reason=None,
                           method="reverse_frame_fp64_bvh")
        if row["reason"] == "off_surface_witness":
            # A rejected surface point cannot establish a gap. A separately
            # verified volume and interior witness can still establish overlap.
            row["surface_issue"] = row["reason"]
        # A verified separation already excludes containment. No dependency
        # on a Boolean backend is necessary for ordinary clearance-only pairs.
        if not audit and row["geometry"] == "separated" and status not in ("hard", "contained"):
            row.update(overlap_m3=0., volume_method="separation")
            return row
        row["volume_method"] = "manifold_mesh64"
        hit = solids.intersection(sn, a, b, include_mesh=include_mesh)
        row.update(hit)
        if hit.get("volume_issue"):
            # A gap-based violation is still quantifiable. Never certify a
            # zero-volume result on a sliver below floating-point resolution.
            # A standalone measurement can resolve a touch only when a
            # separating plane independently rules out positive volume.
            if (not audit and row["surface_gap_m"] is not None
                    and (status == "contact" or
                         (status is None and row["geometry"] == "contact"
                          and hit["volume_issue"] == "subresolution_overlap"
                          and _boxes_cannot_overlap(sn._scene, a, b)))):
                _empty(row)
                if row["complete"]:
                    row.update(quality="bounded_volume", reason="contact_with_volume_bound")
                return row
            return _review(row, hit["volume_issue"])
        if hit.get("region_issue"):
            return _review(row, hit["region_issue"])
        if not hit["overlap_m3"]:
            return _empty(row)
        contained = row["surface_gap_m"] is not None and row["lower_m"] > sn._opts.eps_touch
        if contained:
            row["contains"], row["component_ids"] = _containment(sn, a, b)
        # Positive volume is an observation even for an exempt pair. Do not
        # infer an MTV from its box, or a clearance deficit from a nested gap.
        excluded = row["policy"] == "NOT_APPLICABLE"
        row.update(geometry="contained" if contained else "overlap", quality="measured",
                   complete=True, verdict="NOT_APPLICABLE" if excluded else "BLOCKED",
                   reason="excluded_overlap" if excluded else "positive_intersection",
                   margin_m=None, shortfall_m=None, margin_interval_m=None, shortfall_interval_m=None)
        return row
    except (solids.Unresolved, RuntimeError, ValueError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, solids.Unresolved) else "boolean_operation_failed"
        return _review(row, reason)


def measure_interference(snapshot, a, b, *, include_mesh=False, abs_tol_m=1e-9, max_visits=0):
    """Measure a named pair, whether or not it appears in a policy report.

    A positive volume blocks the stricter material check even if the contact
    heuristic would have passed. Explicitly excluded pairs have no rule verdict.
    """
    return _detail(snapshot, a, b, None, include_mesh=include_mesh,
                   abs_tol_m=abs_tol_m, max_visits=max_visits)


def detail_rows(snapshot, clashes, *, pose_kind=None, target_id=None, scope="all", t=None):
    """Re-measure IDs at this pose. Never borrow coordinates from an earlier row."""
    pose_kind = snapshot._pose_kind if pose_kind is None else pose_kind
    target_id = snapshot._target_id if target_id is None else target_id
    t = snapshot._t if t is None else t
    if (target_id, pose_kind, t) != (snapshot._target_id, snapshot._pose_kind, snapshot._t):
        raise ValueError("mismatched measurement target")
    if pose_kind != "committed" and target_id is None:
        raise ValueError("a named target is required for a hypothetical pose")
    if t is not None and not 0 <= t <= 1:
        raise ValueError("path parameter must be in [0, 1]")
    rows = []
    for raw in clashes:
        status = raw["status"]
        r = _detail(snapshot, raw["a"], raw["b"], status)
        r.update(pose_kind=pose_kind, target_id=target_id, t=t, scope=scope,
                 policy_verdict="REVIEW" if status == "unknown" else "BLOCKED")
        if status == "unknown":
            _review(r, "policy_query_unresolved")
        elif r["complete"] and r["verdict"] != "BLOCKED":
            _review(r, "policy_evidence_mismatch")
        rows.append(r)
    return rows


def _until_cancelled(rows, cancelled):
    """Interrupt a retired scan between pairs, never publishing partial coverage."""
    for row in rows:
        if cancelled():
            raise CancelledError()
        yield row


def plant_details(snapshot, *, scope="all", equipment_classes=EQUIPMENT, timing=False, cancelled=None):
    """Completeness here means every reported policy row has a measurement.

    The independent audit below also inspects pairs the policy scan omits.
    With timing=True, report wall time spent on the policy inventory and on
    measuring its rows separately. Normal exports have no extra timing fields.
    An optional cancellation predicate interrupts work between pairs.
    """
    if timing:
        start = perf_counter()
    report = _inventory(snapshot, scope, equipment_classes)
    if timing:
        inventory_done = perf_counter()
    clashes = report["rows"]
    if cancelled is not None:
        clashes = _until_cancelled(clashes, cancelled)
    rows = detail_rows(snapshot, clashes, scope=scope)
    if timing:
        details_done = perf_counter()
        report.update(inventory_ms=(inventory_done - start) * 1000,
                      detail_ms=(details_done - inventory_done) * 1000)
    pending = {(r["a"], r["b"]) for r in rows if not r["complete"]}
    pending.update((a, b) for a, b in report["pending_pairs"]
                   if a in snapshot._issues or b in snapshot._issues)
    report.update(rows=rows, pending_pairs=sorted(pending), pending_count=len(pending),
                  coverage="reported_policy_pairs", complete=not pending and not report["asset_issues"],
                  units=dict(position="m", distance="m", volume="m3"),
                  bounded_volume_count=sum(r.get("volume_upper_m3") is not None for r in rows),
                  positive_count=sum((r["overlap_m3"] or 0.) > 0 for r in rows))
    return report


def audit_volumes(snapshot, *, scope="all", max_pairs=100000, equipment_classes=EQUIPMENT):
    """Independently inspect every possible solid overlap within a named scope.

    Return positive intersections and unresolved pairs. Pure gaps belong to the
    policy report. The policy scan is used only to annotate the result, never
    to select which positive-volume candidates are checked.
    """
    classes = tuple(equipment_classes)
    report = volume_candidates(snapshot, scope=scope, max_pairs=max_pairs, equipment_classes=classes)
    pairs = report.pop("pairs")
    inventory = _inventory(snapshot, scope, classes)
    policy = {(r["a"], r["b"]): r["status"] for r in inventory["rows"]}
    rows, pending = [], []
    sheets = frozenset(inventory["surface_ids"])
    skipped = 0
    for a, b in pairs:
        if a in sheets or b in sheets:
            skipped += 1
            continue
        status = policy.get((a, b))
        row = _detail(snapshot, a, b, status, audit=True)
        row.update(scope=scope, policy_listed=status is not None,
                   policy_verdict=("NOT_APPLICABLE" if row["policy"] == "NOT_APPLICABLE" else
                                   "REVIEW" if status == "unknown" else "BLOCKED" if status else "CLEAR"))
        if not row["complete"]:
            pending.append((a, b))
        if not row["complete"] or row["overlap_m3"]:
            rows.append(row)
    # A hard clash outside every possible volume box contradicts the audit.
    if not report["omitted_count"]:
        missing = {(a, b) for (a, b), st in policy.items() if st in ("hard", "contained")
                   and a not in sheets and b not in sheets}.difference(pairs)
        for a, b in sorted(missing):
            row = _detail(snapshot, a, b, policy[a, b], audit=True)
            row.update(scope=scope, policy_listed=True)
            rows.append(_review(row, "inconsistent_volume_bounds"))
            pending.append((a, b))
    issues = inventory["asset_issues"]
    if not report["reason"]:
        report["reason"] = "asset_issues" if issues else "unresolved_volume" if pending else None
    return dict(snapshot.context(), **report) | dict(
        rows=rows, coverage="positive_solid_volume", candidates=report["pair_count"],
        pending_pairs=pending, pending_count=len(pending) + report["omitted_count"],
        asset_issues=issues, complete=not issues and not pending and not report["omitted_count"],
        surface_ids=sorted(sheets), surface_pairs_skipped=skipped, reported_count=len(rows),
        bounded_volume_count=sum(r.get("volume_upper_m3") is not None for r in rows),
        units=dict(position="m", distance="m", volume="m3"),
        positive_count=sum((r["overlap_m3"] or 0.) > 0 for r in rows))
