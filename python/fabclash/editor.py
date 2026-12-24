"""Versioned, single-writer edits on a private copy of a Scene.

A ``Scene`` answers "what collides now".  An ``Editor`` adds the rules an editing tool
needs on top of it:

* **Edits declare their scope.**  A move is swept along its whole path. A layout
  change checks only the destination and never authorises transport. Both validate
  the endpoint on a spare copy before swapping it into the live scene.
* **Every command names the revision it was based on.**  An accepted commit and a rule
  change advance the revision; a command that names an older one is answered ``STALE``
  and does nothing.
* **Undo and redo revisit designs.**  They restore only recorded placements in this
  editor under the same rules, recheck the whole plant and advance the revision.
  A restored design can contain violations. Neither command certifies transport.
* **Rigid assemblies move together.**  Objects that share a nonzero group form one
  assembly.  Its first live id is its root; targets are given for roots only and the
  other members follow rigidly. A separate design restoration can replace all poses
  of a misassembled group from a trusted reference registered at construction.
* **Margins are protected.**  The private copy is made with ``protect_margins=True``:
  an object's own clearance also holds against partners it is allowed to touch, unless
  that exact pair was exempted by name.

Results are dicts with ``status`` and ``revision``:

    CLEAR     preview: move passed the sweep or restoration passed the endpoint check
    ACCEPTED  commit: done; ``clashes`` is the plant-wide count afterwards
    BLOCKED   refused; ``sweep`` (path or start pose, with ``initial_index`` for a
              confirmed starting violation), ``reason="endpoint"`` with ``pairs``,
              or ``reason="support"``
    REVIEW    no confirmed starting block, but path or endpoint remains unresolved
    STALE     the command was based on an older revision
    UPDATED   a rule was replaced and the whole scene rechecked
    EMPTY     no such design history step

All poses are absolute 4x4 world transforms in metres.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import count
from operator import index
from threading import RLock
from typing import Iterable, Mapping, NamedTuple

import numpy as np

from ._fabclash import Options, Policy, Scene, screw_pose

# Status codes as the native scene reports them (see fabclash.STATUS_NAMES).
_CLEARANCE = 1
_UNKNOWN = 5
_EPOCHS = count(1)

# Findings of Mesh.diagnose() that disqualify an asset as a solid.
_SOLID_DEFECTS = ("degenerate", "nonmanifold_edges", "misoriented_edges", "self_crossings", "self_contacts")


def _pairs(rows: Mapping) -> dict:
    """``Scene.clashes()`` as {(a, b): status}."""
    return {(int(a), int(b)): int(status) for a, b, status in zip(rows["a"], rows["b"], rows["status"])}


def _is_solid(report: Mapping) -> bool:
    """True if a ``Mesh.diagnose()`` report describes a closed, outward, clean solid.

    The "contained" verdict (one object entirely inside another) relies on this.
    """
    return bool(
        report["closed"]
        and not report["inward"]
        and report["self_checked"]
        and report["volume"] > 0
        and not any(report[key] for key in _SOLID_DEFECTS)
    )


def _flat_limit(scene: Scene, body: int, xf: np.ndarray, lower: bool) -> Fraction:
    """Exact world height of the bottom (``lower``) or top face of an upright solid.

    For a horizontal support plane only; no hidden tolerance and no tilted poses.
    The result is a Fraction so that "resting on" can be compared without rounding.
    """
    if not np.array_equal(xf[2, :3], [0.0, 0.0, 1.0]):
        raise ValueError("support requires a horizontal pose")
    mesh = scene.mesh(scene.mesh_of(body))
    if not mesh.closed:
        raise ValueError("support requires a closed solid")
    z = (mesh.lo if lower else mesh.hi)[2]
    return Fraction(float(z)) + Fraction(float(xf[2, 3]))


class MeasurementInputs(NamedTuple):
    """One committed version. The scene and options are detached from the editor."""

    scene: Scene
    options: Options
    supports: tuple[tuple[int, int], ...]
    epoch: int
    revision: int


class _Placement(NamedTuple):
    """Exact committed world poses, including linked roots and assembly children."""

    epoch: int
    rule_revision: int
    action: str
    ids: np.ndarray
    before: np.ndarray
    after: np.ndarray


class Editor:
    """Create a private revision 0 from a populated Scene.

    Each nonzero group is a rigid assembly. Its first live ID is its root.
    Geometry (including optional workspace volumes) must be in the correct
    initial poses. Explicit groups and Ignore policies are trusted exclusions.
    Every submission uses absolute world target poses, keyed by root ID.

    ``supports`` lists pairs (upper, lower) of solids where the upper one rests on the
    lower one.  Such a pair is exempt from the distance check and is instead verified
    exactly, on every command, by comparing the two horizontal faces.

    ``strict_assets`` refuses any asset that is not a clean closed solid.  Turn it off
    only for data known to be built from overlapping closed parts.

    ``assembly_designs`` optionally registers trusted absolute placements by root
    and member ID. The loader vouches for mesh identity and internal connections,
    since members of the same group are excluded from collision checks. The editor
    validates membership and translations, then checks the external surroundings
    at each restoration. No edit command accepts individual member placements.

    If supplied, movable_roots is the complete set of permitted assembly roots.
    This applies to previews and writes, including grouped and batch edits.
    Omitting it preserves the original API for programmatic scenes.

    Thread-safe: every public method takes one lock, so commands are serialised.
    """

    def __init__(self, scene: Scene, options: Options | None = None, *,
                 supports: Iterable[tuple[int, int]] = (), strict_assets: bool = True,
                 assembly_designs: Mapping[int, Mapping[int, np.ndarray]] | None = None,
                 movable_roots: Iterable[int] | None = None):
        self._lock = RLock()
        self._epoch = next(_EPOCHS)
        self._revision = 0
        self._rule_revision = 0
        self._undo: list[_Placement] = []
        self._redo: list[_Placement] = []
        self._opts = Options() if options is None else options.copy()
        # Edits need the full, fresh answer: no cached verdicts, no stopping at the first hit.
        self._opts.use_cache = False
        self._opts.any_hit = False
        self._scene = scene.fork(protect_margins=True)
        s = self._scene
        self._groups: dict[int, list[int]] = {}  # root id -> members, root first
        self._root: dict[int, int] = {}  # any live id -> its root
        roots: dict[int, int] = {}  # group number -> root id
        verified = set()
        for i in range(s.num_instances):
            if not s.alive(i):
                continue
            m = s.mesh_of(i)
            if strict_assets and m not in verified:
                if not _is_solid(s.mesh(m).diagnose()):
                    raise ValueError(f"solid asset {m} failed diagnostics")
                verified.add(m)
            group = s.group_of(i)
            root = roots.setdefault(group, i) if group else i
            self._root[i] = root
            self._groups.setdefault(root, []).append(i)

        self._movable = None if movable_roots is None else frozenset(_integer_id(i) for i in movable_roots)
        if self._movable is not None and not self._movable.issubset(self._groups):
            raise ValueError("movable_roots must contain live roots only")
        self._designs = self._copy_designs({} if assembly_designs is None else assembly_designs)
        self._supports = tuple((index(a), index(b)) for a, b in supports)
        self._support_policies: dict[tuple[int, int], Policy | None] = {}
        for a, b in self._supports:
            if a not in self._root or b not in self._root or self._root[a] == self._root[b]:
                raise ValueError("support needs two different live assemblies")
            rule = s.rule_for(a, b)
            if rule is None or rule[0] != 0:
                raise ValueError("support cannot waive a margin or an existing exclusion")
            if _flat_limit(s, a, s.transform(a), True) < _flat_limit(s, b, s.transform(b), False):
                raise ValueError("initial support plane is penetrated")
            # Private exemption only. _support_ok rechecks each motion before use.
            self._support_policies[a, b] = s.pair_policy(a, b)
            s.set_pair_policy(a, b, Policy.IGNORE)
        s.check_all(self._opts)
        # Two native scenes share immutable meshes. The spare is either up
        # to date or exactly one successful command behind the active one;
        # _pending is that one command, replayed on the spare before its next use.
        self._spare: Scene | None = s.fork()
        self._pending: tuple[np.ndarray, np.ndarray] | None = None

    # ------------------------------------------------------------------ reading
    @property
    def epoch(self) -> int:
        """Process-local identity, distinct even for two editors at revision zero."""
        return self._epoch

    @property
    def revision(self) -> int:
        """Number of accepted edits, history steps and rule changes so far."""
        with self._lock:
            return self._revision

    def transform(self, body: int) -> np.ndarray:
        """Committed world pose of one object."""
        with self._lock:
            return self._scene.transform(index(body))

    def clashes(self) -> dict:
        """Current violations of the committed scene, as ``Scene.clashes()`` returns them."""
        with self._lock:
            return self._scene.clashes()

    def owner(self, body: int) -> int:
        """Root id of the assembly an object belongs to (its own id if it stands alone)."""
        return self._root[index(body)]

    def measurement_inputs(self) -> MeasurementInputs:
        """Capture public rules, poses and version together, once per committed state.

        The private support exclusion is for moving objects only. Restore the
        public policy for measurement, preserving even the distinction between
        an explicit override and a class default. Like any newly configured
        Scene, the copy needs a scan before consulting its cached clash list.
        A single-pair measurement only needs the poses and rules.
        """
        with self._lock:
            scene = self._scene.fork()
            for (a, b), policy in self._support_policies.items():
                if policy is None:
                    scene.clear_pair_policy(a, b)
                else:
                    scene.set_pair_policy(a, b, policy)
            return MeasurementInputs(scene, self._opts.copy(), self._supports, self._epoch, self._revision)

    def _result(self, status: str, **details) -> dict:
        return dict(status=status, revision=self._revision, **details)

    # ------------------------------------------------------------------ rules
    def set_rule(self, expected: int, a: int, b: int, clearance: float,
                 policy: Policy = Policy.CHECK, same_zone_only: bool = False) -> dict:
        """Replace a class rule, refresh all clashes and invalidate stale edits.

        The rule is applied to a copy, the copy is rechecked in full, and only then does
        it replace the live scene.  The revision advances, so anything previewed under
        the old rule can no longer be committed.
        """
        with self._lock:
            if expected != self._revision:
                return self._result("STALE")
            trial = self._scene.fork()
            trial.set_rule(a, b, clearance, policy, same_zone_only)
            changed = {a, b}
            for up, down in self._supports:
                if {trial.class_of(up), trial.class_of(down)} != changed:
                    continue
                # A named resting contact can waive the object's own clearance.
                # Preserve it for an unchanged zero-gap contact rule. Otherwise
                # the new class requirement must permit the support on its own.
                if (self._support_policies[up, down] == Policy.ALLOW_CONTACT and
                        policy == Policy.ALLOW_CONTACT and clearance == 0):
                    continue
                trial.set_pair_policy(up, down, Policy.CHECK)
                if policy == Policy.IGNORE or trial.rule_for(up, down)[0] != 0:
                    raise ValueError("rule conflicts with named support")
                trial.set_pair_policy(up, down, Policy.IGNORE)
            trial.check_all(self._opts)
            spare = trial.fork()
            self._scene, self._spare, self._pending = trial, spare, None
            self._revision += 1
            self._rule_revision = self._revision
            self._undo.clear()
            self._redo.clear()
            return self._result("UPDATED", clashes=trial.num_clashes)

    # ---------------------------------------------------------- design history
    @property
    def can_undo(self) -> bool:
        with self._lock:
            return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        with self._lock:
            return bool(self._redo)

    def undo(self, expected: int) -> dict:
        """Restore the design preceding the last commit. No travel path is checked."""
        return self._replay(expected, self._undo, self._redo, forward=False)

    def redo(self, expected: int) -> dict:
        """Reapply the last undone design. A new edit discards this branch."""
        return self._replay(expected, self._redo, self._undo, forward=True)

    def _replay(self, expected, source, destination, *, forward) -> dict:
        with self._lock:
            if _integer_id(expected) != self._revision:
                return self._result("STALE", path_checked=False)
            if not source:
                return self._result("EMPTY", path_checked=False)
            step = source[-1]
            if step.epoch != self._epoch or step.rule_revision != self._rule_revision:
                return self._result("STALE", path_checked=False)
            ids = tuple(map(int, step.ids))
            poses = step.after if forward else step.before
            if not self._support_ok(dict(zip(ids, poses))):
                return self._result("BLOCKED", reason="support", path_checked=False)

            # A trusted past placement may predate a repair. Recompute its actual
            # verdict on a detached scene before changing the live pair of buffers
            # or consuming history. No arbitrary user poses enter this path.
            trial = self._scene.fork()
            trial.move(step.ids, poses, self._opts, rigid_group=False)
            trial.check_all(self._opts)
            verdict = "CLEAR"
            if trial.num_clashes:
                verdict = "REVIEW" if _UNKNOWN in trial.clashes()["status"] else "BLOCKED"
            destination.append(step)
            source.pop()
            self._scene, self._spare, self._pending = trial, self._scene, (step.ids, poses)
            self._revision += 1
            return self._result("ACCEPTED", path_checked=False, action=step.action,
                                ids=ids, clashes=trial.num_clashes, verdict=verdict)

    # ------------------------------------------------------------------ moves
    def preview(self, expected: int, targets: Mapping[int, np.ndarray]) -> dict:
        """Check the planned path. Does not mutate placements or reserve a revision."""
        return self._run(expected, targets, False, False)

    def commit(self, expected: int, targets: Mapping[int, np.ndarray], *, repair: bool = False) -> dict:
        """Sweep and validate the endpoint on a private copy, then swap atomically.

        ``repair`` also admits a move that starts inside a clearance violation, provided
        the motion strictly separates the two objects (translations only).
        """
        return self._run(expected, targets, True, repair)

    def _expand(self, targets: Mapping[int, np.ndarray]) -> dict[int, np.ndarray]:
        """Targets for roots -> targets for every member of the assemblies."""
        goals = _expand_assemblies(self._scene, self._groups, targets)
        if self._movable is not None and any(self._root[i] not in self._movable for i in goals):
            raise ValueError("cannot move a fixed assembly")
        return goals

    def assembly_members(self, root: int) -> tuple[int, ...]:
        """Read-only membership for a view or a reference scene."""
        with self._lock:
            return tuple(self._groups[index(root)])

    def expand_targets(self, expected: int, targets: Mapping[int, np.ndarray]) -> tuple[dict, bool]:
        """Resolve a proposal from this revision, including its support constraint.

        A refused pose can still be drawn. The returned Boolean is only the
        support verdict, never an authorisation to commit or a sweep result.
        """
        with self._lock:
            if expected != self._revision:
                raise RuntimeError("stale target revision")
            goals = self._expand(targets)
            return goals, self._support_ok(goals)

    def _support_ok(self, goals: Mapping[int, np.ndarray]) -> bool:
        """True if no named support pair is penetrated at the end of the move."""
        return not self._supports or not any(self._support_failures(self._scene, goals))

    def _support_failures(self, s: Scene, goals: Mapping[int, np.ndarray]):
        """Check the immutable support list against a live or detached pose."""
        for a, b in self._supports:
            if a not in goals and b not in goals:
                continue
            up = goals[a] if a in goals else s.transform(a)
            down = goals[b] if b in goals else s.transform(b)
            # Upright yaw and translation interpolate Z linearly, so extrema
            # of this signed height difference are attained at the endpoints.
            if _flat_limit(s, a, up, True) < _flat_limit(s, b, down, False):
                yield (min(a, b), max(a, b))

    def _separates(self, a: int, b: int, goals: Mapping[int, np.ndarray]) -> bool:
        """True if the move takes a and b strictly apart, judged on their world boxes.

        Every pair of points must get farther apart on every moving axis.  Exact
        rational arithmetic on the translations; rotations are refused.
        """
        s = self._scene

        def delta(i: int) -> list[Fraction]:
            start = s.transform(i)
            end = goals.get(i, start)
            if not np.array_equal(end[:3, :3], start[:3, :3]):
                raise ValueError("repair supports translations only")
            return [Fraction(float(x)) - Fraction(float(y)) for x, y in zip(end[:3, 3], start[:3, 3])]

        lo, hi = s.world_box(a)
        low, high = s.world_box(b)
        diff = [x - y for x, y in zip(delta(a), delta(b))]  # motion of a relative to b
        return any(diff) and all(
            not d or (d > 0 and lo[k] >= high[k]) or (d < 0 and hi[k] <= low[k])
            for k, d in enumerate(diff)
        )

    def _run(self, expected: int, targets: Mapping[int, np.ndarray], commit: bool, repair: bool) -> dict:
        with self._lock:
            # 1. The command must be based on the current revision.
            if expected != self._revision:
                return self._result("STALE")
            goals = self._expand(targets)
            # 2. Named supports are checked exactly, outside the distance engine.
            if not self._support_ok(goals):
                return self._result("BLOCKED", reason="support")
            # 3. The whole path, as one screw motion from the committed poses.
            s = self._scene
            ids = np.array(list(goals), dtype=np.uint32)
            poses = np.stack(list(goals.values()))
            r = s.sweep(ids, poses, self._opts)
            # The sweep excludes initial clashes from advancement. Even a certified
            # t_safe says nothing about these pairs. Only an explicit monotone
            # repair can excuse a known start violation.
            initial = r["initial"]
            for k, (a, b) in enumerate(zip(initial["a"], initial["b"])):
                if initial["status"][k] == _UNKNOWN:
                    continue
                a, b = int(a), int(b)
                repairable = (
                    repair
                    and initial["status"][k] == _CLEARANCE
                    and initial["exact"][k]
                    and initial["distance"][k] > s.tolerance(a) + s.tolerance(b)
                    and self._separates(a, b, goals)
                )
                if not repairable:
                    return self._result("BLOCKED", sweep=r, initial_index=k)
            if (not r["certified"] or _UNKNOWN in r["hits"]["status"]
                    or _UNKNOWN in initial["status"]):
                return self._result("REVIEW", sweep=r)
            if len(r["hits"]["t"]):
                return self._result("BLOCKED", sweep=r)
            if not commit:
                return self._result("CLEAR", sweep=r)
            return self._commit_endpoint(goals, ids, poses, resolved=len(initial["a"]))

    def commit_layout(self, expected: int, targets: Mapping[int, np.ndarray]) -> dict:
        """Replace placements in a design. No sweep or transport approval.

        A layout may start in penetration or cross an obstacle. Every affected
        pair must be clear at the destination, including pairs between two
        relocated assemblies. Unrelated violations remain in the plant report.
        Recompute from the current revision even if the UI already ran a trial.
        """
        with self._lock:
            if isinstance(expected, (bool, np.bool_)):
                raise TypeError("expected an integer revision")
            if index(expected) != self._revision:
                return self._result("STALE", path_checked=False)
            if any(isinstance(i, (bool, np.bool_)) for i in targets):
                raise TypeError("expected integer root IDs")
            return self._layout_endpoint(self._expand(targets), commit=True, action="layout")

    def _copy_designs(self, designs):
        if not isinstance(designs, Mapping):
            raise TypeError("assembly_designs must map roots to member placements")
        result = {}
        for key, members in designs.items():
            root = _integer_id(key)
            group = self._groups.get(root, ())
            if len(group) < 2 or not isinstance(members, Mapping):
                raise ValueError("expected a live multi-member assembly root and its placements")
            if {_integer_id(i) for i in members} != set(group):
                raise ValueError("design must contain exactly the live members of the assembly")
            result[root] = {}
            for i in group:
                pose = np.asarray(members[i])
                if pose.shape != (4, 4) or pose.dtype.kind not in "iuf":
                    raise ValueError("expected a real 4x4 design pose")
                pose = pose.astype(float, copy=True)
                if not np.isfinite(pose).all() or not np.array_equal(pose[3], [0, 0, 0, 1]):
                    raise ValueError("expected a finite homogeneous design pose")
                if not np.array_equal(pose[:3, :3], self._scene.transform(i)[:3, :3]):
                    raise ValueError("assembly design supports translation only")
                result[root][i] = pose
        return result

    def assembly_design(self, root: int) -> dict[int, np.ndarray]:
        """Detached reference for displaying a registered repair."""
        with self._lock:
            design = self._designs.get(_integer_id(root))
            if design is None:
                raise ValueError("no design registered for this assembly root")
            return {i: pose.copy() for i, pose in design.items()}

    def restore_assembly(self, expected: int, root: int, *, commit: bool = False) -> dict:
        """Preview or apply a complete trusted design. No transport approval.

        A rigid translation cannot correct a displaced segment within a pipe run.
        This command takes only the root, rechecking every member against the
        current plant even when some of their absolute poses already match.
        """
        with self._lock:
            if not isinstance(commit, bool):
                raise TypeError("commit must be a boolean")
            if _integer_id(expected) != self._revision:
                return self._result("STALE", path_checked=False)
            goals = self.assembly_design(root)
            if self._movable is not None and root not in self._movable:
                raise ValueError("cannot restore a fixed assembly")
            changed = False
            for i, pose in goals.items():
                current = self._scene.transform(i)
                if not np.array_equal(current[:3, :3], pose[:3, :3]):
                    return self._result("BLOCKED", reason="orientation", path_checked=False)
                changed |= not np.array_equal(current, pose)
            if not changed:
                return self._result("BLOCKED", reason="unchanged", path_checked=False)
            return self._layout_endpoint(goals, commit=commit, action="restore")

    def _layout_endpoint(self, goals, *, commit: bool, action: str) -> dict:
        if not self._support_ok(goals):
            return self._result("BLOCKED", reason="support", path_checked=False)
        ids = np.array(list(goals), dtype=np.uint32)
        poses = np.stack(list(goals.values()))
        # A disappearing Unknown is not evidence that a clash was resolved.
        resolved = sum(status != _UNKNOWN and (a in goals or b in goals)
                       for (a, b), status in _pairs(self._scene.clashes()).items())
        result = self._commit_endpoint(goals, ids, poses, resolved=resolved, commit=commit, action=action)
        result["path_checked"] = False
        return result

    def _commit_endpoint(self, goals, ids, poses, *, resolved: int, commit: bool = True,
                         action: str = "move") -> dict:
        """Callers hold the writer lock and have checked named supports."""
        if not commit:
            # A preview must not consume the spare or its pending replay.
            trial = self._scene.fork()
        else:
            # Detach before mutation. A failed replay, exception or bad endpoint
            # cannot contaminate either the live scene or a retry.
            trial, pending = self._spare, self._pending
            self._spare, self._pending = None, None
            if trial is None:
                trial = self._scene.fork()
            elif pending is not None:
                trial.move(*pending, self._opts, rigid_group=False)
        stats = trial.move(ids, poses, self._opts, rigid_group=False)
        # General move re-evaluates every affected pair, including mover/mover.
        # Its hit count is local to this command, unlike the plant-wide list.
        if stats["clashes"]:
            remaining = _pairs(trial.clashes())
            failed = [(a, b) for a, b in remaining if a in goals or b in goals]
            unknown = any(remaining[pair] == _UNKNOWN for pair in failed)
            return self._result("REVIEW" if unknown else "BLOCKED", reason="endpoint", pairs=failed)
        if not commit:
            return self._result("CLEAR", resolved=resolved, clashes=trial.num_clashes)
        # ids and poses were packed by this editor. Retain no caller-owned arrays.
        before = np.stack([self._scene.transform(i) for i in goals])
        ids.flags.writeable = before.flags.writeable = poses.flags.writeable = False
        self._undo.append(_Placement(self._epoch, self._rule_revision, action, ids, before, poses))
        self._redo.clear()
        # The old live scene becomes the spare, one command behind.
        self._scene, self._spare, self._pending = trial, self._scene, (ids, poses)
        self._revision += 1
        return self._result("ACCEPTED", resolved=resolved, clashes=trial.num_clashes)

    def snapshot(self) -> Scene:
        """Independent copy of the committed poses and rules for read-only diagnostics."""
        with self._lock:
            return self._scene.fork()


def _integer_id(key):
    if isinstance(key, (bool, np.bool_)):
        raise TypeError("expected an integer ID or revision")
    return index(key)


def _expand_assemblies(scene, groups, targets):
    """Expand absolute root targets from a fixed base for sweeps and endpoint trials."""
    goals = {}
    for key, value in targets.items():
        i = index(key)
        if i not in groups:
            raise ValueError("supply live assembly roots only")
        old = scene.transform(i)
        goal = screw_pose(old, np.array(value, dtype=float, copy=True), 1.0)
        goals[i] = goal
        if len(groups[i]) == 1:
            continue
        relative = np.eye(4)
        mid = screw_pose(old, goal, 0.5)
        for j in groups[i][1:]:
            child = scene.transform(j)
            # Pose of the member in the root's frame; it must stay the same.
            relative[:3, :3] = old[:3, :3].T @ child[:3, :3]
            relative[:3, 3] = old[:3, :3].T @ (child[:3, 3] - old[:3, 3])
            target = goal @ relative
            # Independent shortest-angle interpolation can pick opposite
            # branches at a half turn. Never accept a split assembly.
            if not np.allclose(screw_pose(child, target, 0.5), mid @ relative, atol=1e-9, rtol=0):
                raise ValueError("ambiguous assembly turn; specify an intermediate pose")
            goals[j] = target
    if not goals:
        raise ValueError("empty transaction")
    return goals
