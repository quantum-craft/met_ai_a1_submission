"""One interactive gesture on a captured controller revision, with no Kit imports."""
from __future__ import annotations

from time import perf_counter

import numpy as np

from controller import xyz_mm
from fabclash.detail import detail_rows
from fabclash.layout import LayoutTrial


class Motion:
    """Bind the chosen mode and incremental endpoint to one target ID.

    Both rail and slider call preview while moving, then settle on release.
    Only an explicit commit can write; settling is idempotent and read-only.
    A new scenario, rule change or accepted command needs a fresh snapshot.
    """

    def __init__(self, demo, snapshot, *, layout=False):
        if not isinstance(layout, bool):
            raise TypeError("layout must be a boolean")
        self._layout = layout
        self.demo = demo
        self.snapshot = snapshot
        self._epoch = demo.epoch
        self.cancel()
        self._require_base()
        if demo.scenario.subject:
            self._trial = LayoutTrial(snapshot, editor=demo.scenario.editor, motion=True)

    def _require_base(self):
        if self._epoch != self.demo.epoch or not self.snapshot.is_current(self.demo.scenario.editor):
            raise RuntimeError("stale motion snapshot")

    def _invalidate(self):
        self._target_id = self._reply = self._settled = None
        self._moved = frozenset()
        self._clear_endpoint = False
        self._displaced = False

    def cancel(self):
        """Discard both the target and the delta baseline. No editor transaction."""
        self._invalidate()
        self._trial = None

    @property
    def layout(self):
        return self._layout

    @property
    def target_id(self):
        return self._target_id

    @property
    def settled(self):
        """Whether the current target already has a detached endpoint and measured rows."""
        return self._settled is not None and self.is_current(self._target_id)

    def is_current(self, target_id):
        return (target_id is not None and self._target_id == target_id
                and self.demo.is_current(self._reply)
                and self._trial.is_current(target_id, self.demo.scenario.editor))

    def preview(self, mm):
        self._invalidate()
        return self.preview_xyz(self.demo.rail_xyz_mm(mm))

    def preview_xyz(self, xyz):
        """Update one endpoint. Only Move asks the editor to certify the path."""
        # Revoke the previous permission even if this new update raises.
        self._invalidate()
        self._require_base()
        if not self.demo.scenario.subject:
            raise RuntimeError("no moving subject")
        xyz = xyz_mm(xyz)
        if self._trial is None:
            self._trial = LayoutTrial(self.snapshot, editor=self.demo.scenario.editor, motion=True)
        if not self.layout:
            reply = self.demo.preview_xyz(xyz, revision=self.snapshot.revision)
        roots = self.demo.roots_xyz(xyz)
        started = perf_counter()
        frame = self._trial.update(roots)
        elapsed = (perf_counter() - started) * 1000
        self._require_base()
        unresolved = self.snapshot._issues or any(r["status"] == "unknown" for r in frame["affected"])
        blocked = not frame["support_ok"] or bool(frame["affected"])
        endpoint = "REVIEW" if unresolved else "BLOCKED" if blocked else "CLEAR"
        if self.layout:
            reason = ("layout review" if unresolved else "support" if not frame["support_ok"]
                      else "end violation" if blocked else "layout clear")
            reply = self.demo._reply("layout preview", xyz, self.snapshot.revision, endpoint, reason, elapsed)
        if not self.demo.is_current(reply):
            raise RuntimeError("stale motion preview")
        frame.update(xyz_mm=xyz, offset_mm=reply.offset_mm,
                     path_checked=not self.layout and reply.reason != "support",
                     path_status="NOT_CHECKED" if self.layout else reply.status, end_status=endpoint)
        # The UI can freely sort or replace its rows without changing permissions.
        self._target_id = frame["target_id"]
        self._reply = reply
        self._moved = frozenset(frame["moved_ids"])
        self._clear_endpoint = endpoint == "CLEAR"
        # Comparing the reconstructed goals handles 50 mm versus the 50.000...
        # obtained by subtracting two large committed world coordinates.
        primary = self.demo.scenario.subject[0]
        self._displaced = (xyz != self.demo.committed_xyz_mm()
                           and not np.array_equal(roots[primary], self.demo.pose(primary)))
        return reply, frame

    def settle(self, target_id=None):
        """Full endpoint check plus evidence for the affected pairs only."""
        target_id = self._target_id if target_id is None else target_id
        if not self.is_current(target_id):
            raise RuntimeError("stale or missing motion target")
        if self._settled is None:
            target, raw = self._trial.settle(target_id)
            affected = [r for r in raw if r["a"] in self._moved or r["b"] in self._moved]
            rows = detail_rows(target, affected, scope="layout" if self.layout else "drag")
            if not self.is_current(target_id):
                raise RuntimeError("stale motion details")
            self._clear_endpoint = self._clear_endpoint and not affected and not rows
            self._settled = target, rows
        return self._settled

    def can_commit(self, mm, target_id=None):
        try:
            return self.can_commit_xyz(self.demo.rail_xyz_mm(mm), target_id)
        except ValueError:
            return False

    def can_commit_xyz(self, xyz, target_id=None):
        try:
            xyz = xyz_mm(xyz)
        except ValueError:
            return False
        target_id = self._target_id if target_id is None else target_id
        return (self._settled is not None and self._clear_endpoint and self._displaced
                and self.is_current(target_id) and self._reply.status == "CLEAR"
                and self._reply.xyz_mm == xyz)

    def commit(self, mm, target_id=None):
        return self.commit_xyz(self.demo.rail_xyz_mm(mm), target_id)

    def commit_xyz(self, xyz, target_id=None):
        """Consume permission once. Demo/Editor repeats all checks before writing."""
        if not self.can_commit_xyz(xyz, target_id):
            raise RuntimeError("commit requires a current, settled target cleared in this mode")
        preview = self._reply
        self.cancel()
        submit = self.demo.commit_layout_xyz if self.layout else self.demo.commit_xyz
        return submit(preview.xyz_mm, revision=preview.revision, epoch=preview.epoch)
