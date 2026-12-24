"""Edit choices for a committed conflict. No GUI imports or collision verdicts here.

The injected plant and its as-designed reference share IDs, meshes and groups.
Only that data source supplies restoration geometry. Example offsets are inputs,
never precomputed verdicts, minimum displacements or proof of installation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from fabclash import fab


# Editable starting points for the L demo, in mm from the injected placement.
# These are intentionally separate from access rules and from the live trial.
EXAMPLES = {
    13692: (4000, 0, 0),          # machine by the stairs
    13833: (0, 1600, 0),          # one cart affects both a tool and its workspace
    13620: (200, 0, 0),           # restore the service gap
    12579: (5000, 0, 0),          # pump below a precision tool
    13625: (200, 0, 0),           # crate touching a tool
    25483: (-15000, 1650, 0),     # stage a duplicate, never delete it
    25484: (0, 1600, 0),          # escape route
    25485: (0, 1600, -1000),      # also lower the suspended box
}


def pipe_designs(model, source):
    """Only register complete, matching pipe runs with known design coordinates."""
    groups = {}
    for i, group in enumerate(model.group):
        if group:
            groups.setdefault(group, []).append(i)
    result = {}
    for members in groups.values():
        if len(members) < 2 or not all(model.cls[i] == fab.PIPE for i in members):
            continue
        for i in members:
            if (i >= len(source) or source.group[i] != model.group[i]
                    or source.cls[i] != model.cls[i] or source.tag[i] != model.tag[i]
                    or source.meshes[source.mesh[i]] is not model.meshes[model.mesh[i]]):
                raise ValueError("pipe design identity mismatch")
        if any(not np.array_equal(source.xf[i], model.xf[i]) for i in members):
            result[members[0]] = {i: source.xf[i].copy() for i in members}
    return result


@dataclass(frozen=True)
class Choice:
    body: int
    kind: str
    roots: tuple[int, ...] = ()
    note: str = ""


def _choice(demo, i):
    sc = demo.scenario
    m, editor = sc.model, sc.editor
    role, root = m.cls[i], editor.owner(i)
    if role == fab.PIPE:
        try:
            design = editor.assembly_design(root)
        except ValueError:
            return Choice(i, "fixed", note="Pipe connection has no reference design.")
        if not np.array_equal(design[i], editor.transform(i)):
            return Choice(i, "restore", (root,), f"Restore the {len(design)}-part pipe run from its design.")
        return Choice(i, "fixed", note="Already at design position.")
    if role == fab.ACCESS:
        return Choice(i, "fixed", note="Protected area.")
    if role not in (fab.TOOL, fab.PRECISION, fab.MISC, fab.UTILITY, fab.MOVER):
        return Choice(i, "fixed", note="Fixed structure.")
    if i != root or len(editor.assembly_members(root)) != 1:
        return Choice(i, "fixed", note="Attached to a fixed assembly.")
    # The fixture misplaced two machines alone. Their services remained at
    # the installation site. Moving a normally installed tool carries them.
    if role in (fab.TOOL, fab.PRECISION) and i < len(demo._base):
        if not np.array_equal(m.xf[i], demo._base.xf[i]):
            return Choice(i, "move", (i,), "Services stay at the design site.")
        for lot in m.lots:
            for tool in lot.get("tools", ()):
                if tool["id"] == i:
                    roots = (i, tool["access"], *tool["hookups"])
                    if all(editor.owner(j) == j for j in roots):
                        return Choice(i, "move", roots, f"{len(roots)} linked parts.")
        return Choice(i, "fixed", note="Service links unknown.")
    note = "Staging only. Verify duplicate ID." if m.tag[i] == "duplicate" else ""
    return Choice(i, "move", (i,), note)


def choices(demo, row):
    """Never use a trial, a stale list, or an arbitrary ID to pick a subject."""
    sc = demo.scenario
    if (not row or sc.name != "injected" or row.get("scene_id") != sc.name
            or row.get("scope") not in ("all", "equipment_structure")
            or row.get("pose_kind") != "committed" or row.get("epoch") != sc.editor.epoch
            or row.get("revision") != demo.revision):
        return ()
    pair = row["a"], row["b"]
    current = sc.editor.clashes()
    if pair not in zip(current["a"], current["b"]):
        return ()
    return tuple(_choice(demo, i) for i in pair)


def for_body(demo, row, body, kind):
    if kind not in ("move", "restore") or isinstance(body, (bool, np.bool_)):
        raise ValueError("Unsupported repair.")
    for choice in choices(demo, row):
        if choice.body == body and choice.kind == kind:
            return choice
    raise ValueError("Selection expired or fixed. Run Inspect again.")


def example(demo):
    sc = demo.scenario
    if sc.name == "injected" and len(sc.subject) == 1:
        i = sc.subject[0]
        if i in EXAMPLES:
            # A new selection may start from a previously committed location.
            origin = (sc.model.xf[i][:3, 3] - sc.home[i][:3, 3]) * 1000
            return tuple(round(float(x), 3) for x in origin + EXAMPLES[i])
    return None


def pipe_preview(demo, snapshot, row, body):
    """Recheck a whole design assembly, then measure the highlighted pair at the trial."""
    pick = for_body(demo, row, body, "restore")
    editor = demo.scenario.editor
    root, = pick.roots
    if not snapshot.is_current(editor) or snapshot.context()["pose_kind"] != "committed":
        raise ValueError("Stale assembly preview.")
    check = editor.restore_assembly(snapshot.revision, root)
    if check["status"] != "CLEAR":
        raise ValueError(f"Restore {check['status']} / {check.get('reason', 'recheck the plant')}")
    design = editor.assembly_design(root)
    scene = snapshot._scene.fork()
    scene.move(np.array(list(design), dtype=np.uint32), np.stack(list(design.values())),
               snapshot._opts, rigid_group=False)
    scene.check_all(snapshot._opts)
    a, b = row["a"], row["b"]
    result = scene.clashes()
    if (not snapshot.is_current(editor) or len(result["a"]) != check["clashes"]
            or any(i in design or j in design for i, j in zip(result["a"], result["b"]))):
        raise ValueError("Assembly preview disagrees with a fresh plant check.")
    target = replace(snapshot, _scene=scene, _pose_kind="alternative", _target_id=f"restore-{root}")
    return dict(snapshot=target, poses=design, pipe=root, pair=(a, b), epoch=demo.epoch,
                before_count=len(editor.clashes()["a"]), after_count=check["clashes"])


def commit_pipe(demo, preview):
    sc = demo.scenario
    target = preview["snapshot"]
    if not target.is_current(sc.editor) or preview["epoch"] != demo.epoch:
        raise ValueError("Stale assembly preview.")
    root = preview["pipe"]
    if (target.context()["target_id"] != f"restore-{root}"
            or target.context()["pose_kind"] != "alternative"
            or not set(preview["pair"]).intersection(sc.editor.assembly_members(root))):
        raise ValueError("Assembly preview does not match the intended run.")
    result = sc.editor.restore_assembly(target.revision, root, commit=True)
    if result["status"] != "ACCEPTED":
        raise ValueError(f"Restore {result['status']} / run Inspect again.")
    ids = sc.editor.assembly_members(root)
    demo._sync_reference(goal={i: demo.pose(i) for i in ids})
    return ids
