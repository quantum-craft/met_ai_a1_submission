"""Reproducible checks on a new factory, without Kit or a reference factory.

The input contains geometry and policy only. A separate test oracle knows the
analytical separation of each pair and supplies trial translations. No part of
the editor is asked to infer a correction or optimize placement.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory


DEFAULT_SEED = 61031
REQUIRED_MM = 25
ROOT = Path(__file__).resolve().parents[1]


def _prism(height):
    # Explicit outward-wound triangles, footprint 1 m x 1 m, local origin at centre.
    corners = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]
    return {
        "vertices": [[x, y, z] for z in (-height/2, height/2) for x, y in corners],
        "triangles": [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
        ],
    }


def generate(seed=DEFAULT_SEED):
    """Return a portable scene and a separate list of signed face gaps in mm."""
    rng = random.Random(seed)
    gaps = ([-rng.randrange(1, 301) for _ in range(600)]
            + [rng.randrange(1, REQUIRED_MM) for _ in range(400)]
            + [rng.randrange(50, 400) for _ in range(4000)])
    rng.shuffle(gaps)
    objects = []
    # 8 m horizontal pitch, 6 m floor pitch. Even the longest test displacement
    # stays well inside its own cell, so all other pairings are clear.
    for i, gap in enumerate(gaps):
        floor = i // 500
        x, y, z = 8 * (i % 25), 8 * (i // 25 % 20), 6 * floor
        objects.append(dict(id=f"P{i:04d}", mesh="post", role="structure",
                            position=[x, y, z], floor=floor, movable=False))
        objects.append(dict(id=f"M{i:04d}", mesh="sensor", role="precision",
                            position=[x + 1 + gap/1000, y, z], floor=floor, movable=True))
    rng.shuffle(objects)
    scene = dict(name=f"Ten floors {seed}", units="m", objects=objects,
                 meshes={"post": _prism(3), "sensor": _prism(1)},
                 rules=[dict(a="structure", b="precision", policy="check",
                             clearance=REQUIRED_MM / 1000)])
    return scene, gaps


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n",
                    encoding="utf-8")

def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check_gap(row, i, gap, post):
    """Check distance and both witness coordinates against opposing faces."""
    error = abs(row["surface_gap_m"] - gap)
    x, y, z = 8 * (i % 25), 8 * (i // 25 % 20), 6 * (i // 500)
    p, q = row["pa_m"], row["pb_m"]
    if row["a"] != post:
        p, q = q, p
    _require(error <= 1e-10 and abs(p[0] - (x + .5)) <= 1e-10
             and abs(q[0] - (x + .5 + gap)) <= 1e-10
             and abs(p[1] - y) <= .5000000001 and abs(p[2] - z) <= .5000000001
             and math.dist(p[1:], q[1:]) <= 1e-10, f"surface witnesses in cell {i}")
    return error


def _check_overlap(row, i, depth):
    # Unit cross-section across the penetration depth, independently of triangulation.
    x, y, z = 8 * (i % 25), 8 * (i // 25 % 20), 6 * (i // 500)
    px, py, pz = row["point_m"]
    error = abs(row["overlap_m3"] - depth)
    _require(error <= 1e-10 and len(row["regions"]) == 1
             and x + .5 - depth < px < x + .5 and abs(py - y) < .5 and abs(pz - z) < .5,
             f"overlap volume and interior location in cell {i}")
    return error


def _check_motion(demo, before, item, sensor):
    from inspection import Inspector
    from motion import Motion
    import repairs

    demo.select_conflict(item, sensor)
    target = (2000., 0., 0.)
    # Same clear target. A physical move is blocked at its starting position.
    transport = Motion(demo, before.snapshot)
    move, frame = transport.preview_xyz(target)
    _require(move.status == "BLOCKED" and frame["end_status"] == "CLEAR"
             and frame["path_checked"], "move from an overlapping start")
    layout = Motion(demo, before.snapshot, layout=True)
    reply, frame = layout.preview_xyz(target)
    _require(reply.status == "CLEAR" and not frame["path_checked"]
             and frame["after_count"] == 999 and not layout.can_commit_xyz(target),
             "layout preview did not isolate one issue")
    _require(not layout.settle()[1] and layout.can_commit_xyz(target), "settle one layout")
    _require(layout.commit_xyz(target).status == "ACCEPTED" and demo.revision == 1,
             "commit one layout")
    _require(not repairs.choices(demo, item), "old finding survived a revision")
    # Offsets still refer to the original home. Crossing the pillar must fail
    # even though each end of this second path has ample clearance.
    motion = Motion(demo, Inspector(demo).snapshot)
    across, frame = motion.preview_xyz((-3000., 0., 0.))
    _require(across.status == "BLOCKED" and frame["end_status"] == "CLEAR",
             "crossing the post")
    away, _ = motion.preview_xyz((2200., 0., 0.))
    _require(away.status == "CLEAR", "short clear move")
    return dict(start_overlap=move.status, through_post=across.status, away=away.status)


def verify(path, gaps):
    """Use the file loader and the same controller entry points as the GUI."""
    for directory in (ROOT / "python", ROOT / "examples" / "interview"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from controller import Demo
    from inspection import Inspector
    import repairs

    demo = Demo(keep_geometry=True, plant=path)
    editor = demo.scenario.editor
    inspect = Inspector(demo)
    plant = inspect.scan()
    records = {(row["a"], row["b"]): row for row in plant["rows"]}
    labels = {tag: j for j, tag in enumerate(demo.scenario.model.tag)}
    ids = [(labels[f"P{i:04d}"], labels[f"M{i:04d}"]) for i in range(len(gaps))]
    expected = {tuple(sorted(pair)): i for i, pair in enumerate(ids) if gaps[i] < REQUIRED_MM}
    _require(plant["complete"] and len(labels) == 10000 and len(plant["rows"]) == 1000
             and records.keys() == expected.keys(), "initial whole-plant ID set")

    volumes, shortfalls, distances = [], [], []
    for key, i in expected.items():
        row = records[key]
        post, sensor = ids[i]
        actions = {c.body: c.kind for c in repairs.choices(demo, row)}
        _require(actions == {post: "fixed", sensor: "move"}, f"edit permissions in cell {i}")
        _require(row["complete"] and row["verdict"] == "BLOCKED", f"status in cell {i}")
        if gaps[i] < 0:
            volumes.append(_check_overlap(row, i, -gaps[i] / 1000))
        else:
            _check_gap(row, i, gaps[i] / 1000, post)
            shortfalls.append(abs(row["shortfall_m"] - (REQUIRED_MM - gaps[i]) / 1000))
    _require(len(volumes) == 600 and len(shortfalls) == 400 and max(shortfalls) <= 1e-10,
             "quantity or count of clearance violations")

    # Include passing pairs absent from Inspect. Query the actual scene objects.
    for i, (post, sensor) in enumerate(ids):
        if gaps[i] > 0:
            q = inspect.measure_pair(sensor, post)
            verdict = "BLOCKED" if gaps[i] < REQUIRED_MM else "CLEAR"
            _require(q["complete"] and q["verdict"] == verdict
                     and abs(q["required_m"] - REQUIRED_MM / 1000) <= 1e-12,
                     f"measured clearance in cell {i}")
            distances.append(_check_gap(q, i, gaps[i] / 1000, post))

    key = next(k for k, i in expected.items() if gaps[i] < 0)
    first = expected.pop(key)
    motion = _check_motion(demo, inspect, records[key], ids[first][1])
    after = Inspector(demo)
    rows = after.scan()["rows"]
    _require({(r["a"], r["b"]) for r in rows} == expected.keys() and len(rows) == 999,
             "unrelated findings changed")
    updated = after.measure_pair(*ids[first])
    _require(updated["verdict"] == "CLEAR", "pair not refreshed")
    _check_gap(updated, first, 2 + gaps[first] / 1000, ids[first][0])

    # Batch via the Editor API only. This harness supplies the translations.
    targets = {}
    for i in expected.values():
        sensor = ids[i][1]
        pose = editor.transform(sensor)
        pose[0, 3] += 2
        targets[sensor] = pose
    committed = editor.commit_layout(editor.revision, targets)
    final = Inspector(demo).scan()
    _require(committed["status"] == "ACCEPTED" and final["complete"]
             and final["reported_count"] == 0, "batch or fresh final scan")
    return dict(objects=len(labels), floors=10, editable_pairs=len(records),
                overlap_locations=len(volumes), shortfalls=len(shortfalls),
                measured_gaps=len(distances), max_volume_error_m3=max(volumes),
                max_shortfall_error_m=max(shortfalls), max_gap_error_m=max(distances),
                motion=motion, first_pair=ids[first], manual_offset_mm=[2000, 0, 0],
                remaining_after_one=len(rows), batch_targets=len(targets),
                remaining_after_batch=final["reported_count"])


def verify_irregular(path, seed):
    """A separate, rigidly transformed scene with an analytical answer."""
    for directory in (ROOT / "python", ROOT / "examples" / "interview"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from controller import Demo
    from inspection import Inspector
    import repairs

    rng = random.Random(seed)
    angle = rng.uniform(.12, 1.25)
    c, s = math.cos(angle), math.sin(angle)
    ox, oy, oz = (rng.uniform(-150, 150) for _ in range(3))
    # A right triangular prism in x,y >= 0 and x+y <= 2. Two 20 cm blocks
    # straddle the legs halfway along their width, the third is 19 mm clear.
    wedge = dict(vertices=[[x, y, z] for z in (-.5, .5) for x, y in ((0, 0), (2, 0), (0, 2))],
                 triangles=[[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3],
                            [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]])
    objects = []
    for i, (x, y) in enumerate(((0, 0), (.3, 0), (0, .95), (-.119, .4))):
        pose = [[c, -s, 0, ox+c*x-s*y], [s, c, 0, oy+s*x+c*y],
                [0, 0, 1, oz], [0, 0, 0, 1]]
        objects.append(dict(id=f"asset-{rng.getrandbits(64):016x}", mesh="block" if i else "wedge",
                            transform=pose, role="structure" if i else "precision", movable=i == 2))
    ids = [o["id"] for o in objects]
    rng.shuffle(objects)
    _write(path, dict(name="Rotated cell", units="m", objects=objects,
                      meshes=dict(wedge=wedge, block={"box": [.2, .2, .5]}),
                      rules=[dict(a="precision", b="structure", policy="check", clearance=.025)]))
    demo = Demo(plant=path)
    inspector = Inspector(demo)
    for scope in ("all", "equipment_structure"):
        rows = inspector.scan(scope)["rows"]
        pairs = {frozenset((r["name_a"], r["name_b"])): r for r in rows}
        _require(len(rows) == len(pairs) == 3, "one object must have three findings")
        for i in (1, 2, 3):
            r = pairs[frozenset((ids[0], ids[i]))]
            _require(r["complete"] and r["verdict"] == "BLOCKED", "rotated finding")
            if i == 3:
                _require(abs(r["surface_gap_m"]-.019) < 1e-9, "rotated 19 mm gap")
            else:
                _require(abs(r["overlap_m3"]-.1*.2*.5) < 1e-10, "rotated overlap volume")
                x, y, z = r["regions"][0]["point_m"]
                u, v = c*(x-ox)+s*(y-oy), -s*(x-ox)+c*(y-oy)
                inside = (.2 < u < .4 and 0 < v < .1) if i == 1 else (0 < u < .1 and .85 < v < 1.05)
                _require(inside and abs(z-oz) < .25, "rotated interior point")
            actions = sorted(item.kind for item in repairs.choices(demo, r))
            _require(actions == ["fixed", "move" if i == 2 else "fixed"], "fixed endpoint permissions")
    return dict(objects=4, findings=3, fixed_pairs=2, yaw_degrees=math.degrees(angle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--write-plant", type=Path,
                        help="save input JSON and exit unless --output is also supplied")
    parser.add_argument("--output", type=Path, help="save the verification report as JSON")
    args = parser.parse_args()
    if args.write_plant and args.output and args.write_plant.resolve() == args.output.resolve():
        parser.error("input plant and verification report must have different paths")
    model, gaps = generate(args.seed)
    with TemporaryDirectory() as tmp:
        path = args.write_plant or Path(tmp) / "plant.json"
        _write(path, model)
        if args.write_plant:
            print("Generated", path)
            if not args.output:
                return
        report = dict(seed=args.seed, **verify(path, gaps),
                      rotated_cell=verify_irregular(Path(tmp) / 'cell.json', args.seed))
        if args.output:
            _write(args.output, report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
