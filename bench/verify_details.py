"""Validate one JSON export of the injected L-plant policy report.

    python bench/verify_details.py details.json

Regenerates input geometry only. No pair search, Boolean library or saved scene
is used to check witness points. This checks the twelve seeded violations, not
absence of other intersections outside the policy scan.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from fabclash import fab


# Metres, cubic metres. Two analytical controls and six rounded regression
# references. The latter detect changes but cannot establish absolute accuracy.
RISER = (220, 11682)
BOX = (15231, 25485)
STAIRS = (11496, 13692)
VOLUMES = {
    RISER: 32 * .1**2 * math.sin(2 * math.pi / 64) * .75,
    BOX: .8 * .8 * .5,
    STAIRS: .880658584,
    (3272, 11735): .004898348,
    (13638, 25483): 29.685007130,
    (15227, 25484): .800000000,
    (13626, 13833): .130043040,
    (13627, 13833): .298043040,
}
GAPS = {  # surface distance, required distance
    (13625, 13703): (0., .100),
    (420, 11698): (.010, .025),
    (13616, 13620): (.400, .600),
    (12579, 13677): (5.1, 6.0),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, label, tol=1e-9):
    require(type(actual) in (int, float) and abs(actual - expected) <= tol,
            f"{label} expected {expected}, received {actual}")


def vector(value):
    v = np.asarray(value)
    require(v.shape == (3,) and v.dtype.kind in "fiu" and np.isfinite(v).all(), "invalid xyz")
    return v.astype(float)


def triangles(model, i):
    vertices, faces = model.meshes[model.mesh[i]].geometry()
    pose = model.xf[i]
    return (vertices @ pose[:3, :3].T + pose[:3, 3])[faces]


def inside(tris, p):
    """Sum oriented triangle solid angles on the original positive parts.

    At an interior point shared by two overlapping solid parts, the count can
    exceed one. This test is specific to this synthetic asset family.
    """
    a, b, c = np.moveaxis(tris - p, 1, 0)
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))

    def dot(u, v):
        return (u * v).sum(axis=1)

    numer = dot(a, np.cross(b, c))
    denom = la*lb*lc + lc*dot(a, b) + la*dot(b, c) + lb*dot(c, a)
    count = np.arctan2(numer, denom).sum() / (2 * math.pi)
    return count > .5 and abs(count - round(count)) < 1e-7


def on_face(tris, face, p):
    """Check the witness on its claimed source triangle, not just either box."""
    require(type(face) is int and 0 <= face < len(tris), "invalid source triangle")
    a, b, c = tris[face]
    basis = np.stack([b-a, c-a], axis=1)
    uv, _, rank, _ = np.linalg.lstsq(basis, p-a, rcond=None)
    return (rank == 2 and min(uv) >= -1e-8 and uv.sum() <= 1 + 1e-8
            and np.linalg.norm(a + basis @ uv - p) <= 1e-9)


def check_region(region, bodies):
    low, high = map(vector, region["region_box_m"])
    p = vector(region["point_m"])
    size = vector(region["region_size_m"])
    require(np.all(low < p) and np.all(p < high), "interior point outside region box")
    require(np.allclose(high - low, size, atol=1e-9, rtol=0), "region dimensions")
    require(0 < region["overlap_m3"] <= np.prod(size) + 1e-9, "volume outside box bounds")
    for tris in bodies:
        vertices = tris.reshape(-1, 3)
        require(np.all(low >= vertices.min(0) - 1e-9) and np.all(high <= vertices.max(0) + 1e-9),
                "region box exceeds source bounds")
        require(inside(tris, p), "reported point outside source solid")
    return low, high


def check_overlap(row, pair, bodies):
    expected = VOLUMES[pair]
    close(row["overlap_m3"], expected, "volume", 1e-12 if pair in (RISER, BOX) else 1e-9)
    require(row["geometry"] == ("contained" if pair == BOX else "overlap"), "geometry")
    require(row["point_kind"] == "interior", "point kind")
    lo, hi = check_region(row, bodies)
    parts = row["regions"]
    require(parts, "no regions")
    bounds = [check_region(part, bodies) for part in parts]
    require(np.allclose(lo, np.min([box[0] for box in bounds], 0), atol=1e-9, rtol=0)
            and np.allclose(hi, np.max([box[1] for box in bounds], 0), atol=1e-9, rtol=0),
            "aggregate box differs from region bounds")
    volumes = sorted((part["overlap_m3"] for part in parts), reverse=True)
    close(sum(volumes), row["overlap_m3"], "region volume sum")
    if pair == STAIRS:
        require(len(parts) == 3, "expected three stair regions")
        for measured, ref in zip(volumes, [.817270265, .038333886, .025054433]):
            close(measured, ref, "stair region volume")
        require(len({tuple(part["point_m"]) for part in parts}) == 3, "duplicate stair marker")


def check_gap(row, pair, bodies):
    gap, required = GAPS[pair]
    if gap == 0 and row["overlap_m3"] is None:
        # The exact input floats can straddle a nominal contact by a few ulps.
        require(row["quality"] == "bounded_volume" and row["volume_issue"] == "subresolution_overlap",
                "unlabelled volume uncertainty")
        require(0 < row["volume_upper_m3"] < 1e-12, "unexpected volume bound")
        close(row["boolean_volume_m3"], 0., "contact Boolean result", 0.)
    else:
        close(row["overlap_m3"], 0., "zero overlap", 0.)
    close(row["surface_gap_m"], gap, "surface gap")
    close(row["required_m"], required, "required gap")
    close(row["shortfall_m"], required-gap, "shortfall")
    pa, pb = vector(row["pa_m"]), vector(row["pb_m"])
    close(math.dist(pa, pb), gap, "witness distance")
    for tris, face, p in zip(bodies, (row["ta"], row["tb"]), (pa, pb)):
        require(on_face(tris, face, p), "witness off reported face")


def verify(report, model=None):
    """Raise on mismatch, even when the Python interpreter uses -O."""
    json.dumps(report, allow_nan=False)
    if model is None:
        model = fab.make_fab(**fab.SIZES["L"])
        fab.inject_violations(model)
    require(report["complete"] is True and report["pending_count"] == 0
            and report["asset_issues"] == [], "incomplete policy report")
    require(report["coverage"] == "reported_policy_pairs" and report["positive_count"] == 8
            and report["reported_count"] == 12, "wrong coverage or totals")
    require(report["units"] == dict(position="m", distance="m", volume="m3"), "invalid units")
    require(report["scope"] == "all" and report["unit"] == "m" and report["frame"] == "world"
            and report["pose_kind"] == "committed", "wrong scope, unit, frame or pose")
    remaining = set(VOLUMES) | set(GAPS)
    for row in report["rows"]:
        pair = row["a"], row["b"]
        require(all(type(i) is int for i in pair) and pair in remaining,
                f"unexpected or repeated pair {pair}")
        remaining.remove(pair)
        try:
            status = ("contained" if pair == BOX else "hard" if pair in VOLUMES
                      else "clearance" if GAPS[pair][0] else "contact")
            require(row["status"] == status and row["verdict"] == "BLOCKED", "classification")
            require(row["complete"] is True and row["method"] and row["quality"], "missing evidence")
            for field in ("scene_id", "epoch", "revision", "pose_kind", "frame", "unit"):
                require(row[field] == report[field], f"inconsistent {field}")
            for i, side in zip(pair, ("a", "b")):
                require(row["name_" + side] == model.tag[i], "object name")
                floor = model.floor[i]
                require(row["floor_" + side] == (None if floor < 0 else floor), "floor")
            bodies = [triangles(model, i) for i in pair]
            if pair in VOLUMES:
                check_overlap(row, pair, bodies)
            else:
                check_gap(row, pair, bodies)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"pair {pair} failed verification ({exc})") from exc
    require(not remaining, f"missing pairs {sorted(remaining)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON from console.py details --json")
    args = parser.parse_args()
    try:
        # json.loads(bytes) also handles the UTF-16 BOM from Windows PowerShell.
        verify(json.loads(args.report.read_bytes()))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(1, f"FAIL {exc}\n")
    print("PASS 12 injected pairs, 8 positive volumes, 3 stair regions, 4 gap/contact checks")


if __name__ == "__main__":
    main()
