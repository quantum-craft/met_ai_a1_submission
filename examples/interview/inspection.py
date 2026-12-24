"""Snapshot-bound data for the inspection panel. No Kit or renderer imports.

A report holds small, serializable rows. Fetch drawing geometry only for the
selected pair, in the same coordinate frame and version as the reported result.
"""
from __future__ import annotations

import math
from dataclasses import replace
from operator import index

import numpy as np

import controller as ctl
import fabclash as fc
from fabclash import fab, shapes
from fabclash.detail import detail_rows
from fabclash.measure import _id


# Historical example IDs for proposals.py and regression tests only.
STAIR_PAIR = (11496, 13692)


class Inspector:
    """Read the selected Demo through one immutable capture per editor revision."""

    def __init__(self, demo: ctl.Demo):
        sc = demo.scenario
        if sc is None:
            raise RuntimeError("open a scenario before inspecting it")
        self._demo = demo
        self._scenario = sc
        # Only the generated fixtures declare unions of overlapping positive parts.
        self._snapshot = fc.measurement_snapshot(
            sc.editor, model=sc.model, scene_id=sc.name, strict=sc.external,
            assembly_meshes=() if sc.external else range(len(sc.model.meshes)))

    @property
    def snapshot(self):
        sc = self._demo.scenario
        if sc is not self._scenario or not self._snapshot.is_current(sc.editor):
            raise RuntimeError("stale inspection: capture the current scenario and revision")
        return self._snapshot

    @property
    def scan_key(self):
        """Selection can change the demo epoch without changing the editor revision."""
        sn = self.snapshot
        return self._demo.epoch, sn.epoch, sn.revision

    def detached_snapshot(self):
        """Only immutable mesh assets and read-only metadata may cross the thread boundary."""
        sn = self.snapshot
        return replace(sn, _scene=sn._scene.fork(protect_margins=True),
                       _opts=sn._opts.copy(), _solid_cache={})

    def scan(self, scope="all"):
        return fc.plant_details(self.snapshot, scope=scope)

    def measure_pair(self, a, b):
        """Measure either a violation or a passing pair on this committed revision."""
        return fc.measure_interference(self.snapshot, a, b)

    def reference_body(self, pair):
        """A unique single-part movable body with a different design placement."""
        sc = self._scenario
        source = sc.design
        if source is None:
            return None
        eligible = []
        for i in pair:
            if not 0 <= i < len(source) or sc.links.get(i) != (i,):
                continue
            if len(sc.editor.assembly_members(i)) != 1:
                continue
            if (source.meshes[source.mesh[i]] is sc.model.meshes[sc.model.mesh[i]]
                    and not np.array_equal(source.xf[i], sc.editor.transform(i))):
                eligible.append(i)
        return eligible[0] if len(eligible) == 1 else None

    def compare(self, pair=None):
        """Use a declared design pose on a detached endpoint only."""
        snap = self.snapshot
        if pair is None:
            # The standalone demo API can infer the pair only for a unique finding.
            rows = self.scan("equipment_structure")["rows"]
            pair = (rows[0]["a"], rows[0]["b"]) if len(rows) == 1 else ()
        machine = self.reference_body(pair)
        if machine is None:
            raise ValueError("no unambiguous alternative layout for this selection")
        source = self._scenario.design
        trial = fc.LayoutTrial(snap, editor=self._scenario.editor)
        change = trial.update({machine: source.xf[machine].copy()})
        target, _ = trial.settle(change["target_id"], pose_kind="alternative")
        report = fc.plant_details(target)
        structure = fc.plant_details(target, scope="equipment_structure")
        before = self.scan("equipment_structure")
        if change["after_count"] != report["reported_count"]:
            raise RuntimeError("layout comparison and policy report disagree")
        return dict(pair=tuple(pair), before_count=change["before_count"], after_count=change["after_count"],
                    before_structure=before["reported_count"], after_structure=structure["reported_count"],
                    poses={i: target._scene.transform(i) for i in change["moved_ids"]},
                    delta=change["delta"], snapshot=target, report=report, structure_report=structure,
                    path_checked=False, target_id=change["target_id"])


def _check_matches(row, fresh):
    """Compare measured evidence; an equally close point can be a different minimizer."""
    for key in ("geometry", "verdict", "policy", "quality", "quantity"):
        if row[key] != fresh[key]:
            raise ValueError(f"selected pair has inconsistent {key}")
    for key in ("overlap_m3", "surface_gap_m", "required_m", "shortfall_m", "volume_upper_m3"):
        old, new = row.get(key), fresh.get(key)
        # Never confuse a positive sliver with a measured zero or a missing volume.
        if old is None or new is None or old == 0 or new == 0:
            same = old == new
        else:
            same = math.isclose(old, new, rel_tol=1e-9, abs_tol=0. if key.endswith("m3") else 1e-12)
        if not same:
            raise ValueError(f"selected pair has inconsistent {key}")
    if len(row["regions"]) != len(fresh["regions"]):
        raise ValueError("selected pair has inconsistent regions")


def selected(snapshot, row):
    """Return poses in A,B order and a detached row with optional world-space mesh.

    A missing or unresolved measurement must not revive a previous mesh. A stale
    report is rejected even if a different proposal has the same editor version.
    """
    if any(k not in row or row[k] != v for k, v in snapshot.context().items()):
        raise ValueError("row belongs to another snapshot or pose")
    a, b = (_id(snapshot._scene, row[key]) for key in ("a", "b"))
    if a == b or any(row.get(k) != v for k, v in snapshot.labels(a, b).items()):
        raise ValueError("row does not match source pair")
    poses = {i: snapshot._scene.transform(i) for i in (a, b)}
    if not row["complete"]:
        # There is no authority to improve a REVIEW by silently changing the
        # search budget or retrying on other data during a display operation.
        unresolved = dict(row, point_m=None, point_kind="unavailable", regions=[])
        unresolved.pop("intersection_mesh", None)
        return poses, unresolved

    if row.get("volume_issue") and "policy_verdict" in row:
        # An interval-only contact remains a policy shortfall. The standalone
        # solid query cannot certify zero volume and would return REVIEW here.
        fresh, = detail_rows(snapshot, [row], scope=row["scope"])
    else:
        fresh = fc.measure_interference(snapshot, a, b, abs_tol_m=row["abs_tol_m"], include_mesh=True)
    for key in ("status", "scope", "policy_verdict", "input_um"):
        if key in row:
            fresh[key] = row[key]
    if fresh["complete"]:
        _check_matches(row, fresh)
        if fresh["overlap_m3"] and not fresh.get("intersection_mesh"):
            raise ValueError("positive intersection has no drawing mesh")
    else:
        fresh.update(point_m=None, point_kind="unavailable", regions=[])
        fresh.pop("intersection_mesh", None)
    return poses, fresh


def column(gap_um: int):
    """Build the CLI column pair in a separate, read-only measurement scene."""
    if isinstance(gap_um, (bool, np.bool_)):
        raise TypeError("gap must be an integer in micrometres")
    um = index(gap_um)
    if um < 0:
        raise ValueError("gap cannot be negative")
    model = fab.FabModel(keep_geometry=True)
    model.add_mesh("column", shapes.box((1., 1., 3.)))
    model.add_mesh("precision", shapes.box())
    model.place("column", shapes.xform(), fab.STRUCT)
    model.place("precision", shapes.xform((1 + um / 1e6, 0, 0)), fab.PRECISION, clearance=.025)
    sc = ctl.Scenario("column", model, [], np.array([1., 0., 0.]))
    sn = fc.measurement_snapshot(model.build(), model=model, scene_id=f"column_{um}um")
    row = fc.measure_interference(sn, 0, 1)
    status = {"CLEAR": "clear", "REVIEW": "unknown"}.get(row["verdict"])
    if status is None:
        status = "contact" if row["geometry"] == "contact" else "clearance"
    row.update(status=status, input_um=um)
    return sc, sn, row
