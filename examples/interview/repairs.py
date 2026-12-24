"""Resolve edit permissions using the current scene, independent of findings.

The scene loader declares movable roots and linked roots. The synthetic fixture
also supplies reference poses for restoring a whole service run.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from fabclash import fab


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


def demo_links(model, base, editor, selected):
    """Adapt the synthetic asset catalogue to the same root map as imports."""
    links = {i: (i,) for i, role in enumerate(model.cls)
             if role in (fab.UTILITY, fab.MISC, fab.MOVER) and editor.owner(i) == i
             and len(editor.assembly_members(i)) == 1}
    for lot in model.lots:
        for tool in lot.get("tools", ()):
            body = tool["id"]
            roots = (body, tool["access"], *tool["hookups"])
            if all(editor.owner(i) == i for i in roots):
                # In the simulated installation an isolated displacement leaves
                # service connections at their reference placement.
                links[body] = (body,) if not np.array_equal(model.xf[body], base.xf[body]) else roots
    if selected:
        links.setdefault(selected[0], tuple(selected))
    # The generator may add a loose tool without a service lot.
    for i in range(len(base), len(model)):
        if model.cls[i] in (fab.TOOL, fab.PRECISION) and editor.owner(i) == i:
            links.setdefault(i, (i,))
    return links


def choice(demo, i):
    """Selection is by membership, never by a particular offending ID."""
    sc = demo.scenario
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(sc.model):
        raise ValueError("Unknown object ID.")
    i = int(i)
    root = sc.editor.owner(i)
    roots = sc.links.get(root)
    if roots:
        count = sum(len(sc.editor.assembly_members(j)) for j in roots)
        note = f"Root #{root}, {count} linked parts." if count > 1 else ""
        if sc.design is None or i >= len(sc.design):
            action = "Translate the whole group" if count > 1 else "Adjust XYZ"
            note = f"{note} No reference design. {action} in Edit.".strip()
        return Choice(i, "move", roots, note)
    if root in sc.restorable:
        design = sc.editor.assembly_design(root)
        if not np.array_equal(design[i], sc.editor.transform(i)):
            return Choice(i, "restore", (root,), f"Inspect can restore all {len(design)} pipe parts from the reference design.")
        return Choice(i, "fixed", note="This part is already at its reference position.")
    if sc.external:
        return Choice(i, "fixed", note="Fixed by plant data. No reference design. Choose a movable object.")
    reason = {fab.ACCESS: "Protected area.", fab.PIPE: "Fixed connection.",
              fab.STRUCT: "Fixed structure."}.get(sc.model.cls[i], "Fixed by plant data.")
    return Choice(i, "fixed", note=reason)


def choices(demo, row):
    """Never use a trial, a stale list, or an arbitrary ID to pick a subject."""
    sc = demo.scenario
    if (not row or row.get("scene_id") != sc.name
            or row.get("scope") not in ("all", "equipment_structure")
            or row.get("pose_kind") != "committed" or row.get("epoch") != sc.editor.epoch
            or row.get("revision") != demo.revision):
        return ()
    pair = row["a"], row["b"]
    current = sc.editor.clashes()
    if pair not in zip(current["a"], current["b"]):
        return ()
    return tuple(choice(demo, i) for i in pair)


def for_body(demo, row, body, kind):
    if kind not in ("move", "restore") or isinstance(body, (bool, np.bool_)):
        raise ValueError("Unsupported repair.")
    for choice in choices(demo, row):
        if choice.body == body and choice.kind == kind:
            return choice
    raise ValueError("Selection expired or fixed. Run Inspect again.")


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
