"""Import the solid subset of integer-micrometre .fab into a guarded Editor.

A ``.fab`` file is a line-oriented text description of a small scene.  Blank lines and
anything after ``#`` are ignored.  Lengths are whole micrometres.

    class   NAME
    rule    CLASS_A CLASS_B CLEARANCE
    box     NAME  LOX LOY LOZ  HIX HIY HIZ
    mesh    NAME  solid  FILE.obj                 (a file next to the .fab)
    body    NAME  ASSET CLASS  X Y Z  CLEARANCE TOLERANCE
    part    NAME  BODY ASSET                      (more geometry of the same assembly)
    zone    NAME  BODY ASSET CLASS CLEARANCE TOLERANCE   (a keep-out volume it carries)
    share   ZONE_A ZONE_B                         (two zones that may overlap)
    support UPPER LOWER                           (UPPER rests on LOWER)
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from ._fabclash import Mesh, Options, Policy, Scene
from .editor import Editor
from .shapes import box, xform

def _rows(file: Path) -> Iterator[tuple[int, list[str]]]:
    """Yield (line number, fields) for every line that has content."""
    with file.open(encoding="utf-8-sig") as src:
        for number, line in enumerate(src, 1):
            tokens = line.split("#", 1)[0].split()
            if tokens:
                yield number, tokens


def _value(token: str, margin: bool = False) -> float:
    """A whole number of micrometres -> metres.  Coordinates up to 1 km, margins 0 to 100 m."""
    x = int(token)
    if not (0 <= x <= 100_000_000 if margin else abs(x) <= 1_000_000_000):
        raise ValueError("micrometre value out of range")
    return x / 1_000_000


def _mesh(path: Path) -> Mesh:
    """Read the triangles-only subset of OBJ: ``v x y z`` and ``f i j k``, indices from 1."""
    vertices, faces = [], []
    for number, row in _rows(path):
        if len(row) == 4 and row[0] == "v":
            vertices.append([_value(v) for v in row[1:]])
        elif len(row) == 4 and row[0] == "f":
            face = [int(i) - 1 for i in row[1:]]
            if min(face) < 0:
                raise ValueError("expected positive OBJ indices")
            faces.append(face)
        else:
            raise ValueError(f"expected vertex or triangle at {path}:{number}")
    if not vertices or not faces or any(max(f) >= len(vertices) for f in faces):
        raise ValueError("empty OBJ or invalid triangle index")
    return Mesh(np.asarray(vertices), np.asarray(faces, dtype=np.uint32))


def load_editor(path, options: Options | None = None) -> tuple[Editor, dict[str, int]]:
    """Return (Editor, name-to-id). Initial coordinates and margins are in µm.
    Use metre-valued world poses for all subsequent editor calls. Only
    validated solids are accepted. Native floating-point threshold rules apply.

    Any error is re-raised as ValueError with the file name and line number in front.
    """
    file = Path(path).resolve()
    s = Scene()
    classes, assets, ids, roots = {}, {}, {}, {}
    supports, zones, rules = [], set(), set()
    # Number of whitespace-separated fields per command, the command word included.
    arity = dict(box=8, mesh=4, body=9, zone=7, part=4, rule=4, support=3, share=3)
    arity["class"] = 2
    for line, row in _rows(file):
        try:
            cmd = row[0]
            if arity.get(cmd) != len(row):
                raise ValueError("unknown command or wrong number of fields")
            name = row[1]
            if cmd == "class":
                if name in classes or len(classes) >= 64:
                    raise ValueError("duplicate class or more than 64 classes")
                classes[name] = len(classes)
            elif cmd == "rule":
                a, b = classes[name], classes[row[2]]
                key = tuple(sorted((a, b)))
                if key in rules:
                    raise ValueError("duplicate rule")
                rules.add(key)
                s.set_rule(a, b, _value(row[3], True))
            elif cmd in ("box", "mesh"):
                if name in assets:
                    raise ValueError("duplicate asset")
                if cmd == "box":
                    lo, hi = np.array([_value(x) for x in row[2:]]).reshape(2, 3)
                    if np.any(hi <= lo):
                        raise ValueError("invalid box bounds")
                    mesh = Mesh(*box(hi - lo, center=(hi + lo) / 2))
                else:
                    # Only files inside the scene's own folder may be referenced.
                    target = (file.parent / row[3]).resolve()
                    if row[2] != "solid" or not target.is_relative_to(file.parent):
                        raise ValueError("expected a local solid OBJ")
                    mesh = _mesh(target)
                assets[name] = s.add_mesh(mesh)
            elif cmd in ("body", "part", "zone"):
                if name in ids:
                    raise ValueError("duplicate object")
                if cmd == "body":
                    # A body starts a new rigid assembly; parts and zones join it.
                    asset = assets[row[2]]
                    cls = classes[row[3]]
                    pose = xform(tuple(_value(x) for x in row[4:7]))
                    gap, err = (_value(x, True) for x in row[7:])
                    group = len(roots) + 1
                    roots[name] = cls, pose, gap, err, group
                else:
                    cls, pose, gap, err, group = roots[row[2]]
                    asset = assets[row[3]]
                    if cmd == "zone":
                        # A zone has its own class and clearance; its tolerance adds to the body's.
                        zones.add(name)
                        cls = classes[row[4]]
                        gap = _value(row[5], True)
                        err += _value(row[6], True)
                        if err > 100.:
                            raise ValueError("inherited error too large")
                ids[name] = s.add_instance(asset, pose, cls, gap, group, tolerance=err)
            elif cmd == "share":
                if name not in zones or row[2] not in zones or s.group_of(ids[name]) == s.group_of(ids[row[2]]):
                    raise ValueError("share requires zones with different owners")
                s.set_pair_policy(ids[name], ids[row[2]], Policy.IGNORE)
            elif cmd == "support":
                if name in zones or row[2] in zones:
                    raise ValueError("support needs physical solids")
                supports.append((ids[name], ids[row[2]]))
        except (KeyError, ValueError, OverflowError) as exc:
            raise ValueError(f"{file}:{line}: {exc}") from exc
    if not ids:
        raise ValueError("empty scene")
    return Editor(s, options, supports=supports), ids
