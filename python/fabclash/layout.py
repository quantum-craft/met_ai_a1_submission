"""Endpoint-only proposals on a captured layout. No editor writes or path approval."""
from __future__ import annotations

from dataclasses import replace
from itertools import count

import numpy as np

from . import clash_table
from ._fabclash import Policy, screw_pose
from .editor import _expand_assemblies
from .measure import _id

_TARGETS = count(1)


def _states(rows):
    return {(r["a"], r["b"]): r["status"] for r in rows}


def _difference(before, after):
    """Pair identity survives a status change. Unknown never proves resolution."""
    out = {k: [] for k in ("added", "persistent", "resolved", "changed", "pending")}
    for pair in sorted(before.keys() | after.keys()):
        old, new = before.get(pair), after.get(pair)
        if "unknown" in (old, new):
            category = "pending"
        elif old is None:
            category = "added"
        elif new is None:
            category = "resolved"
        else:
            category = "persistent" if old == new else "changed"
        out[category].append(dict(a=pair[0], b=pair[1], before=old, after=new))
    return out


class LayoutTrial:
    """One selection and one committed revision, for use on a single UI thread.

    update() moves the reusable scratch scene. settle() rebuilds that endpoint
    from the captured base, checks it independently of earlier pointer events,
    and returns a detached snapshot for the detail layer. Never commit this copy.
    Recreate on revision, editor, asset or selection change. When displaying a
    result asynchronously, check is_current against the active editor as well.
    """

    def __init__(self, snapshot, *, editor=None, motion=False):
        if snapshot._pose_kind != "committed":
            raise ValueError("layout requires a committed base")
        if motion and editor is None:
            raise ValueError("motion requires a live editor for support checks")
        self.base = snapshot
        self._editor = editor
        self._motion = motion
        self._check_version()
        self._opts = snapshot._opts.copy()
        self._opts.use_cache = self._opts.any_hit = False
        self._opts.classify = True
        self._work = snapshot._scene.fork()
        # Captures from a Scene may never have been scanned, and an Editor
        # capture may have restored public policies for private supports.
        self._work.check_all(self._opts)
        self._original = _states(self._rows(self._work, snapshot._supports))
        self._previous = self._original
        self._previous_id = None
        self._selection = None
        self._latest = None
        self._groups = {}
        if editor is None:
            roots = {}
            for i in range(self._work.num_instances):
                if self._work.alive(i):
                    g = self._work.group_of(i)
                    root = roots.setdefault(g, i) if g else i
                    self._groups.setdefault(root, []).append(i)

    def _rows(self, scene, supports):
        rows = clash_table(scene, names=self.base._names)
        if supports:
            # The height check authorises this contact only. Never drop an
            # unresolved or positive penetration report on this basis.
            rows = [r for r in rows if r["status"] != "contact" or (r["a"], r["b"]) not in supports]
        return rows

    def _check_version(self):
        if self._editor is not None and not self.base.is_current(self._editor):
            raise RuntimeError("stale layout revision")

    def _revoke_failed(self, scene, goals):
        """Use only on a disposable pose. Overrides must never outlive the target."""
        failed = frozenset(self._editor._support_failures(scene, goals))
        for a, b in failed:
            # An explicit ALLOW_CONTACT could otherwise hide a shallow downward
            # move inside the normal depth tolerance. Keep valid neighbours.
            scene.set_pair_policy(a, b, Policy.CHECK)
        return self.base._supports - failed

    def is_current(self, target_id, editor=None):
        """A second target supersedes the first even without a new revision."""
        return (target_id is not None and target_id == self._latest
                and (self._editor is None or self.base.is_current(self._editor))
                and (editor is None or self.base.is_current(editor)))

    def _expand(self, targets):
        scene = self.base._scene
        roots = {_id(scene, k): v for k, v in targets.items()}
        if self._editor is None:
            goals, support_ok = _expand_assemblies(scene, self._groups, roots), True
        else:
            goals, support_ok = self._editor.expand_targets(self.base.revision, roots)
        if self._selection is not None and self._selection != goals.keys():
            raise ValueError("selection changed; create a new trial")
        # Resting contacts have a separate height constraint, not just a
        # pair policy. This endpoint-only API cannot approve their relocation.
        if not self._motion and any(a in goals or b in goals for a, b in self.base._supports):
            raise ValueError("moving named supports requires a support-aware transaction")
        return goals, support_ok

    def update(self, targets):
        """Submit all absolute root poses in one call, including mover/mover pairs."""
        self._check_version()
        self._latest = None
        goals, support_ok = self._expand(targets)
        ids, poses = np.array(list(goals), np.uint32), np.stack(list(goals.values()))
        self._work.move(ids, poses, self._opts, rigid_group=False)
        scene, supports = self._work, self.base._supports
        if not support_ok:
            # Isolate the exceptional full check from the next pointer event.
            scene = self._work.fork()
            supports = self._revoke_failed(scene, goals)
            scene.check_all(self._opts)
        rows = self._rows(scene, supports)
        current = _states(rows)
        self._check_version()
        self._selection = frozenset(goals)
        self._ids, self._poses, self._support_ok = ids, poses, support_ok
        self._latest = f"target-{next(_TARGETS)}"
        previous_count, previous_id = len(self._previous), self._previous_id
        delta = _difference(self._previous, current)
        self._previous = current
        self._previous_id = self._latest
        affected = [dict(r, present_at_start=(r["a"], r["b"]) in self._original)
                    for r in rows if r["a"] in goals or r["b"] in goals]
        return dict(self.base.context(), pose_kind="target", target_id=self._latest,
                    path_checked=False, support_ok=support_ok, moved_ids=sorted(goals), before_count=len(self._original),
                    previous_count=previous_count, delta_from_target_id=previous_id,
                    after_count=len(current), affected=affected, delta=delta)

    def settle(self, target_id, *, pose_kind="target", t=None):
        """Recheck a named endpoint or an explicitly sampled pose on its screw path.

        The endpoint must agree with the incremental frame. A path sample has
        independent geometry and is never used as continuous clearance evidence.
        """
        if not self.is_current(target_id):
            raise RuntimeError("stale layout target")
        poses = self._poses
        if pose_kind == "path_sample":
            if isinstance(t, bool) or not isinstance(t, (float, int)) or not 0 < t < 1:
                raise ValueError("path sample requires 0 < t < 1")
            poses = np.stack([screw_pose(self.base._scene.transform(int(i)), xf, t)
                              for i, xf in zip(self._ids, self._poses)])
        elif pose_kind not in ("target", "alternative") or t is not None:
            raise ValueError("invalid layout pose or parameter")
        scene = self.base._scene.fork()
        scene.move(self._ids, poses, self._opts, rigid_group=False)
        supports = self.base._supports
        if not self._support_ok:
            # A sampled pose can be legal even when the target is below a slab.
            supports = self._revoke_failed(scene, dict(zip(map(int, self._ids), poses)))
        scene.check_all(self._opts)
        rows = self._rows(scene, supports)
        if t is None:
            if _states(rows) != self._previous:
                raise RuntimeError("incremental and full endpoint scans disagree")
            if any(not np.array_equal(self._work.transform(i), scene.transform(i)) for i in self._selection):
                raise RuntimeError("incremental and full endpoint poses disagree")
        self._check_version()
        return replace(self.base, _scene=scene, _opts=self._opts.copy(),
                       _target_id=target_id, _pose_kind=pose_kind, _t=t, _supports=supports), rows
