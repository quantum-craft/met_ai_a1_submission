"""Scenarios and commands of the interview demo.  No GUI code and no GUI imports.

Both the Omniverse window and the console script use this module. The rules that keep
the demo honest live here, where they can be tested without a window:

* The engine owns the poses.  A front end sends "offset the subject by this many
  millimetres" and gets a ``Reply``; it never sends coordinates read back from the
  display.  (USD stores instance positions in single precision: on the 160 m plant
  that is up to 7.5 micrometres off, more than the engine's 1 micrometre contact
  tolerance.)
* Offsets stay relative to the home pose captured at open or explicit selection.
  Switching subjects rebases once on the committed state and changes the epoch.
* Every change goes through ``fabclash.Editor``. Move requires path clearance.
  Layout checks a design endpoint only; it cannot certify a physical move.
* Each scenario is a plant of its own, built from scratch by ``open``.  Object ids
  repeat across scenarios, so every ``Reply`` carries the scenario name and an epoch
  that changes on every ``open``.

Units: the engine works in metres; everything this module shows is in millimetres.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from numbers import Real
from operator import index
from pathlib import Path

import numpy as np

import fabclash as fc
from fabclash import fab, shapes
import repairs

MM = 1000.0
XYZ = tuple[float, float, float]


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected finite millimetres")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("expected finite millimetres") from exc
    if not math.isfinite(value):
        raise ValueError("expected finite millimetres")
    return value


def xyz_mm(values) -> XYZ:
    """Detach an input vector, retaining double precision until rendering."""
    if not isinstance(values, (tuple, list, np.ndarray)) or np.shape(values) != (3,):
        raise ValueError("expected three finite world offsets in millimetres")
    x, y, z = values
    return _finite(x), _finite(y), _finite(z)

# The two objects the demo is built around.  Both ids belong to the "L" plant with the
# generator's default seed; tests/test_interview.py pins everything said about them.
MACHINE = 18401  # a tool whose 14 hook-up lines go down through slab openings
INSTRUMENT = (
    13677  # a precision instrument that keeps 1 m clear of everything but its own lines
)

SCENARIOS = {
    "clean": "Whole plant, as designed",
    "injected": "Whole plant with 11 design errors",
    "move": "Move a machine with its work area and 14 lines",
    "instrument": "A foreign pipe near a precision instrument",
    "review": "A move the engine cannot certify",
}


# ----------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Limit:
    """The pair of objects that decided a reply, with the engine's closest points."""

    a: int
    b: int
    name_a: str
    name_b: str
    distance_mm: float
    required_mm: float
    violating: bool  # False: the path stops here, still outside the threshold
    point_a: tuple  # world coordinates in metres, for drawing the marker
    point_b: tuple


@dataclass(frozen=True)
class Reply:
    """One command's outcome. STALE is informational and cannot authorize a move."""

    scenario: str
    epoch: int
    command: str  # preview, commit, layout preview, layout commit or rule
    offset_mm: float | None  # rail coordinate only for targets on that axis
    based_on: int  # the revision the command was checked against
    revision: int  # the editor's revision after the command
    status: str  # CLEAR, ACCEPTED, BLOCKED, REVIEW, STALE or UPDATED
    reason: str  # one of the keys of REASONS
    proven_mm: (
        float | None
    )  # length of path, from the committed pose, with a proof of clearance
    stop_mm: (
        float | None
    )  # the same point as an offset from home: where to draw the limit
    limit: Limit | None
    violations: int | None  # plant-wide count after an accepted commit or a rule change
    ms: float  # time spent inside the editor call
    xyz_mm: XYZ | None = None  # requested world-axis displacement from home
    stop_xyz_mm: XYZ | None = None  # world-axis displacement at the certified stop


@dataclass(frozen=True)
class PlantCheck:
    """A full check of the scenario's plant."""

    objects: int
    triangles: int
    possible_pairs: int  # n (n - 1) / 2
    candidates: int  # pairs that reached the exact mesh query
    rows: list  # violations, as fabclash.clash_table() lists them
    ms: float


@dataclass(frozen=True)
class CudaComparison:
    """The same whole-plant check with and without the CUDA filter, run alternately."""

    available: bool  # False: this build or this machine has no CUDA; the other fields are empty
    rounds: int = 0
    cpu_ms: float = 0.0  # medians
    cuda_ms: float = 0.0
    violations: int = 0  # identical in every run, or the comparison raises
    candidates: int = 0
    proved_clear: int = (
        0  # pairs the GPU proved far enough apart, in single precision with an error bound
    )
    sent_back: int = 0  # Near and Unknown both need the CPU distance query
    reason: str = ""


REASONS = {
    "path clear": "the whole path is proven clear",
    "committed": "path and end pose passed; the revision advanced",
    "near limit": "the path comes down to the required distance here; before this point it is proven clear",
    "path violation": "the path enters a violation",
    "start violation": "the current placement violates a rule; use Layout to revise the design",
    "layout clear": "no affected violations at the target; path not checked",
    "layout committed": "design updated; path not checked",
    "layout review": "endpoint unresolved; path not checked",
    "no subject": "no moving subject; use Check the whole plant",
    "end violation": "the end pose violates a rule",
    "support": "the target penetrates a named support plane",
    "no proof": "the engine could not certify this path; nothing is released on samples alone",
    "stale": "the command is from a different session or revision; preview again",
    "rule updated": "the rule changed, the plant was rechecked, earlier previews are void",
}


# ----------------------------------------------------------------------------- scenarios
@dataclass
class Scenario:
    """One self-contained plant, the group of objects the slider moves, and where it started."""

    name: str
    model: fab.FabModel
    subject: list  # ids that move together; every one is the root of its own assembly
    axis: np.ndarray  # unit vector of the slider, world frame
    expected: list = field(default_factory=list)  # the planted violations, if any
    home: dict = field(default_factory=dict)  # id -> 4x4 pose when selected
    editor: fc.Editor | None = None  # the only writer
    reference: fc.Scene | None = (
        None  # protected copy for whole-plant checks and what-ifs
    )
    supports: tuple = ()  # named (upper, lower) support constraints, if any
    links: dict = field(default_factory=dict)  # permitted root -> roots to move together
    restorable: frozenset = frozenset()
    source: Path | None = None
    title: str = ""
    plant: object | None = None
    anchor: int | None = None  # selected part for the gizmo and World fields
    design: fab.FabModel | None = None  # source catalogue shared by copies with stable local indices

    @property
    def external(self):
        return self.source is not None


def _clean(base):
    return Scenario("clean", base.copy(), [], np.array([1.0, 0.0, 0.0]), design=base)


def _injected(base):
    model = base.copy()
    expected, _, _ = fab.inject_violations(model)
    return Scenario("injected", model, [], np.array([1.0, 0.0, 0.0]), expected=expected, design=base)


def _move(base):
    model = base.copy()
    tool = next(
        t for lot in model.lots for t in lot.get("tools", []) if t["id"] == MACHINE
    )
    # The tool, its work area and its lines are separate assemblies in the plant model,
    # so all of them have to be named.  Sending the tool alone would leave the lines behind.
    return Scenario(
        "move",
        model,
        [tool["id"], tool["access"], *tool["hookups"]],
        np.array([1.0, 0.0, 0.0]),
    )


def _instrument(base):
    model = base.copy()
    lo, hi = model.world_box(INSTRUMENT)
    plo, phi = model.dims("hookup_5")
    # A pipe that is not one of the instrument's own lines: 1.2 m clear of it on the +x
    # side, centred on it in y, 0.5 m above its floor.  The slider moves it towards the
    # instrument, so an offset of 900 mm leaves a gap of 300 mm.
    start = shapes.xform(
        (
            hi[0] + 1.2 - plo[0],
            0.5 * (lo[1] + hi[1]) - 0.5 * (plo[1] + phi[1]),
            lo[2] + 0.5 - plo[2],
        )
    )
    pipe = model.place(
        "hookup_5", start, fab.PIPE, floor=model.floor[INSTRUMENT], tag="guest_pipe"
    )
    return Scenario("instrument", model, [pipe], np.array([-1.0, 0.0, 0.0]))


def _review(base):
    # Two unit boxes that may touch, face to face.  Pushing one into the other keeps the
    # distance at zero the whole way, so no distance argument can certify the path.
    model = fab.FabModel(keep_geometry=base.geometry is not None)
    model.add_mesh("box", shapes.box((1.0, 1.0, 1.0)))
    model.rules = [(0, 0, 0.0, fc.Policy.ALLOW_CONTACT, False)]
    model.place("box", shapes.xform((0.0, 0.0, 0.0)), 0, tag="fixed_box")
    pushed = model.place("box", shapes.xform((1.0, 0.0, 0.0)), 0, tag="pushed_box")
    return Scenario("review", model, [pushed], np.array([-1.0, 0.0, 0.0]))


_BUILDERS = {
    "clean": _clean,
    "injected": _injected,
    "move": _move,
    "instrument": _instrument,
    "review": _review,
}


# ----------------------------------------------------------------------------- controller
class Demo:
    """One open scenario at a time.  Single-threaded: a front end calls it from its UI thread."""

    def __init__(self, size: str = "L", keep_geometry: bool = False, *, plant=None):
        self.size = size
        self.keep_geometry = keep_geometry
        self._base = None
        self._epoch = 0
        self.scenario: Scenario | None = None
        if plant is not None:
            self.open_plant(plant)
        else:
            self._example_base()

    def _example_base(self):
        if self.size != "L":
            raise ValueError("The interview cameras and object IDs require plant L.")
        if self._base is None:
            self._base = fab.make_fab(**fab.SIZES[self.size], keep_geometry=self.keep_geometry)

    def open_plant(self, path):
        """Parse and validate a replacement before changing the live session."""
        from fabclash.plant_io import load_plant
        path = Path(path).resolve()
        plant = load_plant(path)
        sc = Scenario("external", plant.model, [], np.array([1., 0., 0.]),
                      editor=plant.editor, source=path, title=plant.name, plant=plant,
                      links={root: (root,) for root in plant.movable})
        return self._activate(sc)

    def open(self, name: str) -> Scenario:
        """Build the scenario from scratch.  This is also the reset: nothing carries over."""
        if name == "external" and self.scenario and self.scenario.external:
            return self.open_plant(self.scenario.source)
        self._example_base()
        sc = _BUILDERS[name](self._base)
        scene = sc.model.build()
        # The synthetic assets are assembled from overlapping closed parts, which the
        # editor's strict solid check refuses.  The demo says so on screen.
        designs = repairs.pipe_designs(sc.model, self._base) if name == "injected" else None
        sc.editor = fc.Editor(scene, supports=sc.supports, strict_assets=(name == "review"),
                              assembly_designs=designs)
        sc.links = repairs.demo_links(sc.model, self._base, sc.editor, sc.subject)
        sc.restorable = frozenset(designs or ())
        sc.title = name
        return self._activate(sc)

    def _activate(self, sc):
        sc.reference = sc.editor.snapshot()
        sc.reference.check_all()
        for i in sc.subject:
            if sc.editor.owner(i) != i:
                raise ValueError(f"object {i} is not the root of its assembly")
            sc.home[i] = sc.editor.transform(i).copy()
        sc.anchor = sc.subject[0] if sc.subject else None
        self._epoch += 1
        self.scenario = sc
        return sc

    def reset(self) -> Scenario:
        return self.open(self.scenario.name)

    def select_stair_machine(self):
        """Legacy name of the explicit layout exercise. Derive the subject from live findings."""
        from fabclash.reports import EQUIPMENT
        sc = self.scenario
        if sc.subject or sc.design is None:
            raise ValueError("open the layout example before selecting a subject")
        roles = sc.model.cls
        candidates = set()
        for row in fc.clash_table(sc.editor):
            pair = row["a"], row["b"]
            for i, j in (pair, pair[::-1]):
                if roles[i] in EQUIPMENT and roles[j] == fab.STRUCT and repairs.choice(self, i).kind == "move":
                    candidates.add(i)
        if len(candidates) != 1:
            raise ValueError("the layout exercise requires a unique movable equipment finding")
        self.select_object(candidates.pop())

    def select_conflict(self, row, body):
        """Select a live, movable side of a committed plant finding for Layout."""
        pick = repairs.for_body(self, row, body, "move")
        self._select(pick.roots, anchor=pick.body)

    def select_object(self, body):
        """A committed live object may be selected even with no policy violation."""
        pick = repairs.choice(self, body)
        if pick.kind != "move":
            raise ValueError(pick.note or "This object cannot be translated.")
        self._select(pick.roots, anchor=pick.body)

    def _select(self, roots, *, anchor=None):
        sc = self.scenario
        if not roots or sc.links.get(roots[0]) != tuple(roots) or any(sc.editor.owner(i) != i for i in roots):
            raise ValueError("expected assembly roots")
        anchor = roots[0] if anchor is None else anchor
        if sc.editor.owner(anchor) not in roots:
            raise ValueError("selection anchor is outside the assembly")
        sc.anchor = anchor
        sc.home = {i: sc.editor.transform(i).copy() for i in (*roots, anchor)}
        sc.subject = list(roots)
        self._epoch += 1  # invalidate even an old preview at this same revision

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def revision(self) -> int:
        return self.scenario.editor.revision

    @property
    def can_undo(self) -> bool:
        return self.scenario is not None and self.scenario.editor.can_undo

    @property
    def can_redo(self) -> bool:
        return self.scenario is not None and self.scenario.editor.can_redo

    def is_current(self, reply: Reply) -> bool:
        """False once the scenario was reopened or the revision moved on after the reply."""
        return (
            reply.status != "STALE"
            and reply.epoch == self._epoch
            and reply.scenario == self.scenario.name
            and reply.revision == self.revision
        )

    # -- poses
    def members(self) -> tuple[int, ...]:
        """Include every child, even when the subject list contains only roots."""
        sc = self.scenario
        return tuple(i for root in sc.subject for i in sc.editor.assembly_members(root))

    def home_xyz_mm(self) -> XYZ:
        """World position of the selected part at the start of this edit."""
        sc = self.scenario
        return xyz_mm(sc.home[sc.anchor][:3, 3] * MM) if sc.subject else (0., 0., 0.)

    def committed_xyz_mm(self) -> XYZ:
        """World-axis displacement of the primary root, measured from home."""
        sc = self.scenario
        if not sc.subject:
            return (0., 0., 0.)
        i = sc.subject[0]
        return xyz_mm((sc.editor.transform(i)[:3, 3] - sc.home[i][:3, 3]) * MM)

    def rail_xyz_mm(self, offset_mm: float) -> XYZ:
        return xyz_mm(self.scenario.axis * _finite(offset_mm))

    def rail_offset_mm(self, xyz) -> float | None:
        """Return a signed rail value only if it represents the full 3D goal."""
        delta = xyz_mm(xyz)
        along = float(self.scenario.axis @ delta)
        return along if np.array_equal(self.scenario.axis * along, delta) else None

    def roots_xyz(self, xyz) -> dict:
        """Absolute root goals in metres. Preserve each root's distinct home pose."""
        sc = self.scenario
        shift = np.eye(4)
        shift[:3, 3] = np.asarray(xyz_mm(xyz)) / MM
        return {i: shift @ sc.home[i] for i in sc.subject}

    def targets_xyz(self, xyz) -> dict:
        """Full poses for drawing, including targets the support test would refuse."""
        roots = self.roots_xyz(xyz)
        return self.scenario.editor.expand_targets(self.revision, roots)[0] if roots else {}

    def targets(self, offset_mm: float) -> dict:
        """Absolute world poses of the subject, ``offset_mm`` along the axis from HOME."""
        return self.targets_xyz(self.rail_xyz_mm(offset_mm))

    def committed_offset_mm(self) -> float:
        """Signed rail projection for the legacy single-axis controls."""
        return float(self.scenario.axis @ self.committed_xyz_mm())

    def pose(self, i: int) -> np.ndarray:
        """Committed pose of any object, subject or not."""
        return self.scenario.editor.transform(i)

    def poses(self) -> dict:
        """Committed poses of the subject, for a front end to draw."""
        sc = self.scenario
        return {i: sc.editor.transform(i) for i in self.members()}

    # -- whole-plant checks (read-only)
    def _poses_match(self) -> bool:
        sc = self.scenario
        return all(
            np.array_equal(sc.reference.transform(i), sc.editor.transform(i))
            for i in self.members()
        )

    def _sync_reference(self, *, goal=None, rule=None):
        """Editor already committed. Recover the mirror without replaying the command."""
        sc = self.scenario
        try:
            if rule is not None:
                sc.reference.set_rule(*rule)
                sc.reference.check_all()
            else:
                sc.reference.move(
                    np.array(list(goal), dtype=np.uint32), np.stack(list(goal.values())), rigid_group=False
                )
            if not self._poses_match():
                raise RuntimeError("committed pose mismatch")
        except Exception as error:
            logging.warning("Restoring reference from the committed Editor: %s", error)
            sc.reference = None
            sc.reference = sc.editor.snapshot()

    def check_plant(self) -> PlantCheck:
        """Recheck the whole plant.  The reference copy must agree with the editor's own list."""
        sc = self.scenario
        t0 = time.perf_counter()
        stats = sc.reference.check_all()
        ms = (time.perf_counter() - t0) * MM
        rows = fc.clash_table(sc.reference, names=sc.model.tag)
        mine = {(r["a"], r["b"], r["status"]) for r in rows}
        theirs = {(r["a"], r["b"], r["status"]) for r in fc.clash_table(sc.editor)}
        if mine != theirs or not self._poses_match():
            raise RuntimeError(
                "reference scene and editor disagree; reopen the scenario"
            )
        n = len(sc.model)
        triangles = sc.model.summary()["world_triangles"]
        return PlantCheck(
            n, triangles, n * (n - 1) // 2, int(stats["candidates"]), rows, ms
        )

    def compare_cuda(self, rounds: int = 20) -> CudaComparison:
        """Time the plant check on the CPU alone and with the CUDA filter in front of it.

        The two are run alternately, in changing order, after a warm-up that also brings
        the graphics card out of its power-saving clock.  Every run must report the same
        violations; a difference is an error, not a statistic.
        """
        if not fc.has_cuda:
            return CudaComparison(False, reason="CPU-only build")
        scene = self.scenario.reference
        try:
            card = fc.Gpu()
        except RuntimeError as error:
            # Only initialization is optional. Never hide a failed comparison.
            return CudaComparison(False, reason=str(error))
        jobs = {"cpu": scene.check_all, "cuda": lambda: scene.check_all_gpu(card)}
        key = lambda: sorted(
            (r["a"], r["b"], r["status"]) for r in fc.clash_table(scene)
        )
        scene.check_all()
        want, times, stats = key(), {"cpu": [], "cuda": []}, None
        for i in range(rounds + 4):
            for name in (("cpu", "cuda") if i % 2 else ("cuda", "cpu")):
                t0 = time.perf_counter()
                out = jobs[name]()
                dt = (time.perf_counter() - t0) * MM
                if key() != want:
                    raise RuntimeError("the CUDA filter changed the result")
                if i >= 4:
                    times[name].append(dt)
                if name == "cuda":
                    stats = out
        return CudaComparison(
            True,
            rounds,
            float(np.median(times["cpu"])),
            float(np.median(times["cuda"])),
            len(want),
            int(stats["candidates"]),
            int(stats["filter_clear"]),
            int(stats["filter_near"]) + int(stats["filter_unknown"]),
        )

    def end_pose_only(self, offset_mm: float) -> list:
        """Violations if the subject simply appeared at the target, ignoring the way there.

        A what-if on a throwaway copy.  It exists to show what a check of the end pose
        alone would approve; nothing is written back.
        """
        return self.end_pose_only_xyz(self.rail_xyz_mm(offset_mm))

    def end_pose_only_xyz(self, xyz) -> list:
        """Endpoint diagnostic including assembly members and support validation."""
        sc = self.scenario
        if not sc.subject:
            return self.check_plant().rows
        goal, support_ok = sc.editor.expand_targets(self.revision, self.roots_xyz(xyz))
        if not support_ok:
            raise ValueError("endpoint violates a named support")
        trial = sc.reference.fork()
        trial.move(np.array(list(goal), dtype=np.uint32), np.stack(list(goal.values())), rigid_group=False)
        trial.check_all()
        return fc.clash_table(trial, names=sc.model.tag)

    # -- commands
    def preview(self, offset_mm: float, revision: int | None = None) -> Reply:
        """Check the straight path from the COMMITTED pose to the target.  Changes nothing."""
        return self.preview_xyz(self.rail_xyz_mm(offset_mm), revision)

    def preview_xyz(self, xyz, revision: int | None = None) -> Reply:
        return self._edit("preview", xyz_mm(xyz), revision)

    def commit(
        self, offset_mm: float, revision: int | None = None, *, epoch: int | None = None
    ) -> Reply:
        """A fresh command uses current state. Replays need both epoch and revision."""
        return self.commit_xyz(self.rail_xyz_mm(offset_mm), revision, epoch=epoch)

    def commit_xyz(self, xyz, revision: int | None = None, *, epoch: int | None = None) -> Reply:
        return self._submit("commit", xyz, revision, epoch)

    def commit_layout_xyz(self, xyz, revision: int | None = None, *, epoch: int | None = None) -> Reply:
        """Write a placement only. No transport path or stopping point is implied."""
        return self._submit("layout commit", xyz, revision, epoch)

    def undo(self, revision: int | None = None, *, epoch: int | None = None) -> dict:
        """Revisit the previous plant design, regardless of the current selection."""
        return self._history(revision, epoch, forward=False)

    def redo(self, revision: int | None = None, *, epoch: int | None = None) -> dict:
        """Reapply an undone design without granting move permission."""
        return self._history(revision, epoch, forward=True)

    def _history(self, revision, epoch, *, forward):
        sc = self.scenario
        if revision is None and epoch is None:
            revision, epoch = self.revision, self.epoch
        if (revision is None or epoch is None or isinstance(epoch, (bool, np.bool_))
                or index(epoch) != self.epoch):
            return dict(status="STALE", revision=self.revision, path_checked=False)
        command = sc.editor.redo if forward else sc.editor.undo
        result = command(revision)
        if result["status"] == "ACCEPTED":
            # The history step can affect objects outside the selected assembly.
            # The editor already ran the full scan, including any restored clashes.
            sc.reference = sc.editor.snapshot()
            if not sc.home.keys().isdisjoint(result["ids"]):
                # Retain the user's offset origin for rigid translations. A design
                # restoration can also change the anchor relative to its root.
                current = {i: self.pose(i) for i in sc.home}
                first = sc.subject[0]
                delta = current[first][:3, 3] - sc.home[first][:3, 3]
                if any(not np.array_equal(pose[:3, :3], sc.home[i][:3, :3]) or
                       not np.allclose(pose[:3, 3] - sc.home[i][:3, 3], delta, atol=1e-12, rtol=0.)
                       for i, pose in current.items()):
                    sc.home = current
        return result

    def _submit(self, command, xyz, revision, epoch):
        xyz = xyz_mm(xyz)
        if (revision is not None or epoch is not None) and (
            epoch != self.epoch or revision is None
        ):
            based_on = self.revision if revision is None else revision
            return self._reply(command, xyz, based_on, "STALE", "stale", 0.0)
        return self._edit(command, xyz, revision)

    def set_rule(
        self,
        class_a: int,
        class_b: int,
        clearance_mm: float,
        revision: int | None = None,
    ) -> Reply:
        """Change the required distance between two classes; the plant is rechecked."""
        sc = self.scenario
        based_on = self.revision if revision is None else revision
        t0 = time.perf_counter()
        r = sc.editor.set_rule(based_on, class_a, class_b, clearance_mm / MM)
        ms = (time.perf_counter() - t0) * MM
        if r["status"] == "STALE":
            return self._reply("rule", None, based_on, "STALE", "stale", ms)
        self._sync_reference(rule=(class_a, class_b, clearance_mm / MM))
        return self._reply(
            "rule",
            None,
            based_on,
            "UPDATED",
            "rule updated",
            ms,
            violations=int(r["clashes"]),
        )

    # -- internals
    def _edit(self, command: str, xyz: XYZ, revision: int | None) -> Reply:
        sc = self.scenario
        based_on = self.revision if revision is None else revision
        if not sc.subject:
            return self._reply(command, xyz, based_on, "BLOCKED", "no subject", 0.0)
        roots = self.roots_xyz(xyz)
        layout = command == "layout commit"
        if not layout:
            start = self.committed_xyz_mm()
            path_mm = math.dist(xyz, start)
        action = {"preview": sc.editor.preview, "commit": sc.editor.commit,
                  "layout commit": sc.editor.commit_layout}[command]
        # Replay the same input to Scene.move on both copies. Reading back a
        # committed rotation and passing it through move normalises it twice.
        # Expansion requires the pre-commit poses of all assembly members.
        reference_goals = None
        if command != "preview" and based_on == self.revision:
            reference_goals, _ = sc.editor.expand_targets(based_on, roots)
        t0 = time.perf_counter()
        r = action(based_on, roots)
        ms = (time.perf_counter() - t0) * MM
        status = r["status"]
        sweep = r.get("sweep")
        if status == "STALE":
            return self._reply(command, xyz, based_on, status, "stale", ms)
        if status == "CLEAR":
            return self._reply(command, xyz, based_on, status, "path clear", ms, proven=path_mm, stop=xyz)
        if status == "ACCEPTED":
            self._sync_reference(goal=reference_goals)
            if layout:
                return self._reply(command, xyz, based_on, status, "layout committed", ms,
                                   violations=int(r["clashes"]))
            return self._reply(command, xyz, based_on, status, "committed", ms,
                               proven=path_mm, stop=xyz, violations=int(r["clashes"]))
        if status == "REVIEW":
            if layout:
                return self._reply(command, xyz, based_on, status, "layout review", ms)
            # A sampled path can have t_safe == 1 without any continuous proof.
            return self._reply(command, xyz, based_on, status, "no proof", ms)
        # BLOCKED: by an event on the path, by the start pose, or by the end pose.
        if sweep is None:
            reason = "support" if r.get("reason") == "support" else "end violation"
            return self._reply(command, xyz, based_on, status, reason, ms)
        if "initial_index" in r:
            limit = self._limit(sweep["initial"], r["initial_index"], violating=True)
            return self._reply(command, xyz, based_on, status, "start violation", ms, limit=limit)
        limit = self._limit(sweep["hits"], 0)
        reason = "path violation" if limit.violating else "near limit"
        proven = stop = None
        if sweep["certified"]:
            t = float(sweep["t_safe"])
            proven = t * path_mm
            stop = tuple(a + t * (b - a) for a, b in zip(start, xyz))
        return self._reply(command, xyz, based_on, status, reason, ms,
                           proven=proven, stop=stop, limit=limit)

    def _limit(self, table: dict, k: int, violating: bool | None = None) -> Limit:
        tag = self.scenario.model.tag
        a, b = int(table["a"][k]), int(table["b"][k])
        return Limit(
            a,
            b,
            tag[a],
            tag[b],
            float(table["distance"][k]) * MM,
            float(table["required"][k]) * MM,
            bool(table["violating"][k]) if violating is None else violating,
            tuple(float(x) for x in table["pa"][k]),
            tuple(float(x) for x in table["pb"][k]),
        )

    def _reply(
        self,
        command,
        xyz,
        based_on,
        status,
        reason,
        ms,
        *,
        proven=None,
        stop=None,
        limit=None,
        violations=None,
    ) -> Reply:
        return Reply(
            self.scenario.name,
            self._epoch,
            command,
            None if xyz is None else self.rail_offset_mm(xyz),
            based_on,
            self.revision,
            status,
            reason,
            proven,
            None if stop is None else self.rail_offset_mm(stop),
            limit,
            violations,
            ms,
            xyz,
            stop,
        )


def describe(reply: Reply) -> str:
    """One line for a status bar or a console.  Distances keep three decimals on purpose:
    'near limit' at 25.005 mm against 25 mm must not read as a collision."""
    head = f"{reply.status:<8} rev {reply.based_on}->{reply.revision}  {REASONS[reply.reason]}"
    if reply.proven_mm is not None and reply.status == "BLOCKED":
        head += f"  | proven clear for {reply.proven_mm:.3f} mm"
    if reply.limit is not None:
        L = reply.limit
        head += f"  | #{L.a} {L.name_a} / #{L.b} {L.name_b}: {L.distance_mm:.3f} mm, required {L.required_mm:.3f} mm"
    return head + f"  | {reply.ms:.3f} ms"
