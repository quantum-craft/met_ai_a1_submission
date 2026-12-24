"""Read a self-contained, metre-based factory scene. See docs/場景格式.md.

No scenario names, reference placements or expected findings enter this loader.
The editor owns poses after loading. Movability is enforced by both the UI and the
editor, independently of geometry, roles and pair policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import fab, shapes
from ._fabclash import Policy
from .editor import Editor, _SOLID_DEFECTS, _is_solid


@dataclass(frozen=True)
class Plant:
    name: str
    model: fab.FabModel
    editor: Editor
    ids: dict[str, int]
    movable: frozenset[int]
    _source: bytes = field(repr=False)
    precision_warning: str = ""

    def save_copy(self, path: str | Path) -> Path:
        """Export one committed revision into a new file, never replacing an existing file."""
        dest = Path(path).absolute()
        if dest.suffix.lower() != ".json" or (os.name == "nt" and ":" in dest.name):
            raise ValueError("choose a new .json file for the scene copy")
        data = json.loads(self._source)
        scene = self.editor.measurement_inputs().scene
        # Preserve the original source's rules exactly. Refuse to drop any API
        # rule changes the GUI cannot represent as an edit to object poses.
        rules = {(a, b): (gap, policy, zoned) for a, b, gap, policy, zoned in _rules(data.get("rules", []))}
        for a in range(len(_ROLES)):
            for b in range(a, len(_ROLES)):
                if scene.class_rule(a, b) != rules.get((a, b), (0.0, Policy.CHECK, False)):
                    raise ValueError("role rules were changed since import")
        identity = np.eye(3)
        for i, row in enumerate(data["objects"]):
            pose = scene.transform(i)
            if "position" in row and np.array_equal(pose[:3, :3], identity):
                row["position"] = pose[:3, 3].tolist()
            else:
                row.pop("position", None)
                row["transform"] = pose.tolist()
            if not np.isfinite(pose).all() or np.any(np.abs(pose[:3, 3]) > _MAX_M):
                raise ValueError(f"invalid committed pose for object {i}")

        # Publish only a fully written file. Windows rename refuses to replace
        # an existing target. On POSIX use an exclusive link instead.
        tmp = NamedTemporaryFile(dir=dest.parent, delete=False, mode="w", encoding="utf-8")
        try:
            with tmp:
                json.dump(data, tmp, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                tmp.write("\n")
            if os.name == "nt":
                os.rename(tmp.name, dest)
            else:
                os.link(tmp.name, dest)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return dest


_ROLES = {name: i for i, name in enumerate(fab.CLASS_NAMES)}
_POLICIES = {"check": Policy.CHECK, "allow_contact": Policy.ALLOW_CONTACT, "ignore": Policy.IGNORE}
_MAX_M = 1e9  # same translation range as Xform::from_matrix4


def _precision_warning(model):
    """Warn before the FP64 spacing changes at 2**19 m. Do not change the datum."""
    xf = np.asarray(model.xf)
    lo = np.asarray(model.mesh_lo)[model.mesh]
    hi = np.asarray(model.mesh_hi)[model.mesh]
    # Include geometry authored in survey coordinates even with zero translation,
    # and the transformed extent of meshes that straddle the warning threshold.
    center = xf[:, :3, 3] + (xf[:, :3, :3] @ ((lo + hi) / 2)[..., None])[..., 0]
    radius = (np.abs(xf[:, :3, :3]) @ ((hi - lo) / 2)[..., None])[..., 0]
    if max(np.abs(xf[:, :3, 3]).max(), np.abs(lo).max(), np.abs(hi).max(),
           (np.abs(center) + radius).max()) >= 500_000:
        return ("Large coordinates (500 km or more). Measurements may need REVIEW. "
                "Subtract a common site origin before importing.")
    return ""


def _validate_asset(mesh):
    report = mesh.diagnose()
    if _is_solid(report):
        return
    issues = [f"{k}={report[k]}" for k in ("open_edges", *_SOLID_DEFECTS) if report[k]]
    if report["inward"]:
        issues.append("inward normals")
    if not report["self_checked"]:
        issues.append("self-intersection check incomplete")
    if not report["volume"] > 0:
        issues.append("nonpositive volume")
    raise ValueError("solid failed diagnostics: " + (", ".join(issues) or "not closed"))


def _fields(row, required, optional=()):
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    missing = set(required).difference(row)
    if missing:
        raise ValueError(f"missing field {min(missing)}")
    for key in row:
        if key not in required and key not in optional:
            raise ValueError(f"unrecognised field {key!r}")


def _name(value):
    if not isinstance(value, str) or not value or not value.isprintable() or value != value.strip():
        raise ValueError(f"expected a nonempty printable name without surrounding whitespace, got {value!r}")
    return value


def _flag(row, field):
    value = row.get(field, False)
    if type(value) is not bool:
        raise ValueError(f"{field} must be true or false")
    return value


def _integer(value, label, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{label} must be an integer from {lo} to {hi}")
    return value


def _metres(value, label, low=0):
    if type(value) not in (int, float) or not low <= value <= _MAX_M:
        raise ValueError(f"{label} must be a finite number from {low} to {_MAX_M} m")
    return float(value)


def _vector(value, label, size=3):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{label} requires {size} coordinates")
    return [_metres(v, label, -_MAX_M) for v in value]


def _mesh(row):
    if isinstance(row, dict) and "box" in row:
        _fields(row, ("box",))
        sizes = _vector(row["box"], "box")
        if min(sizes) <= 0:
            raise ValueError("box dimensions must be positive")
        return shapes.box(sizes)
    _fields(row, ("vertices", "triangles"))
    for key in ("vertices", "triangles"):
        if not isinstance(row[key], list) or not row[key]:
            raise ValueError(f"{key} must be a nonempty array")
    vertices = [_vector(v, "vertex") for v in row["vertices"]]
    # Never let NumPy truncate a float or wrap a negative index into uint32.
    for face in row["triangles"]:
        if not isinstance(face, list) or len(face) != 3:
            raise ValueError("expected three indices per triangle")
        for i in face:
            _integer(i, "triangle index", 0, len(vertices) - 1)
    return vertices, row["triangles"]


def _pose(row):
    if ("position" in row) == ("transform" in row):
        raise ValueError("provide exactly one of position or transform")
    if "position" in row:
        pose = np.eye(4)
        pose[:3, 3] = _vector(row["position"], "position")
        return pose
    matrix = row["transform"]
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise ValueError("transform must be a 4x4 rigid matrix")
    # The native loader checks orthogonality and a positive determinant,
    # then canonicalises rotations entered with float32 precision.
    return np.array([_vector(r, "transform row", 4) for r in matrix])


def _role(name):
    if _name(name) not in _ROLES:
        raise ValueError(f"unknown role {name!r}")
    return _ROLES[name]


def _rules(rows):
    if not isinstance(rows, list):
        raise ValueError("rules must be an array")
    seen = set()
    for i, row in enumerate(rows):
        try:
            _fields(row, ("a", "b", "policy"), ("clearance", "same_zone_only"))
            pair = tuple(sorted((_role(row["a"]), _role(row["b"]))))
            if pair in seen:
                raise ValueError("duplicate unordered role pair")
            seen.add(pair)
            key = _name(row["policy"])
            if key not in _POLICIES:
                raise ValueError(f"unknown policy {key!r}")
            margin = _metres(row.get("clearance", 0), "clearance")
            zoned = _flag(row, "same_zone_only")
            if key == "ignore" and (margin or zoned):
                raise ValueError("ignore excludes the pair regardless of its clearance or zone")
            yield (*pair, margin, _POLICIES[key], zoned)
        except ValueError as exc:
            raise ValueError(f"rules[{i}]: {exc}") from exc


def parse_plant(data: dict) -> Plant:
    """Construct an independent editor from decoded JSON, preserving object order."""
    _fields(data, ("name", "units", "meshes", "objects"), ("rules",))
    name = _name(data["name"])
    if data["units"] != "m":
        raise ValueError("units must be 'm' for vertices, placements and clearances")
    meshes, objects = data["meshes"], data["objects"]
    if not isinstance(meshes, dict) or not meshes:
        raise ValueError("meshes must be a nonempty dictionary")
    if not isinstance(objects, list) or not objects:
        raise ValueError("objects must be a nonempty array")

    m = fab.FabModel(keep_geometry=True)
    # Replace the generated fab's rules. Unspecified pairs use native CHECK/0.
    m.rules = list(_rules(data.get("rules", [])))
    for asset, row in meshes.items():
        try:
            k = m.add_mesh(_name(asset), _mesh(row))
            _validate_asset(m.meshes[k])
            if m.meshes[k].num_components != 1:
                raise ValueError("give each solid its own asset and join placements with group")
        except ValueError as exc:
            raise ValueError(f"meshes[{asset!r}]: {exc}") from exc

    ids, groups, movable = {}, {}, set()
    for i, row in enumerate(objects):
        try:
            _fields(row, ("id", "mesh", "role"), ("position", "transform", "movable", "group",
                                                 "clearance", "tolerance", "floor", "zone"))
            tag, asset = _name(row["id"]), _name(row["mesh"])
            if tag in ids:
                raise ValueError(f"duplicate object id {tag!r}")
            if not m.has(asset):
                raise ValueError(f"unknown mesh {asset!r}")
            allowed = _flag(row, "movable")
            group, root = 0, i
            if "group" in row:
                label = _name(row["group"])
                if label not in groups:
                    groups[label] = (m.new_group(), i, allowed)
                group, root, permission = groups[label]
                if allowed != permission:
                    raise ValueError(f"all members of {label!r} must agree on movable")
            if allowed:
                movable.add(root)
            ids[tag] = m.place(
                asset, _pose(row), _role(row["role"]), tag=tag, group=group,
                floor=_integer(row.get("floor", -1), "floor", -1, 2**31 - 1),
                zone=_integer(row.get("zone", 0), "zone", 0, 2**32 - 1),
                clearance=_metres(row.get("clearance", 0), "clearance"),
                tolerance=_metres(row.get("tolerance", 0), "tolerance"),
            )
        except ValueError as exc:
            raise ValueError(f"objects[{i}]: {exc}") from exc

    # Every mesh, including unused library entries, already passed the editor's
    # solid check above while we still had its source name.
    editor = Editor(m.build(), movable_roots=movable, strict_assets=False)
    for i, row in enumerate(objects):
        if "transform" in row:
            m.xf[i] = editor.transform(i)
    # Detached compact source for Save Copy, independent of changes to the
    # file on disk or the caller's decoded dictionary.
    source = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    warning = _precision_warning(m)
    if warning:
        logging.getLogger(__name__).warning("Plant %r. %s", name, warning)
    return Plant(name, m, editor, ids, frozenset(movable), source, warning)


def _unique(fields):
    row = {}
    for key, value in fields:
        if key in row:
            raise ValueError(f"duplicate JSON field {key!r}")
        row[key] = value
    return row


def load_plant(path: str | Path) -> Plant:
    """Read UTF-8 JSON. Duplicated keys cannot silently change a placement or policy."""
    source = Path(path)
    try:
        with source.open(encoding="utf-8-sig") as stream:
            return parse_plant(json.load(stream, object_pairs_hook=_unique))
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
