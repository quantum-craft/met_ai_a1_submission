"""Offline checks of recorded benchmark data. No collision engine is run."""
import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles


DEFAULT = Path(__file__).resolve().parents[1] / "docs" / "measurements"


def require(ok, description):
    if not ok:
        raise ValueError(description)


def layout(data):
    cases = data["cases"]
    require(data["units"] == "ms" and sorted(c["moved"] for c in cases) == [1, 16, 100, 1000],
            "expected four layout sizes in ms")
    results = []
    for case in cases:
        k = case["moved"]
        require(len(set(case["ids"])) == len(case["ids"]) == k and case["before"] == 0,
                f"{k} movers or initial count")
        ends = sorted((e["x_m"], e["violations"], e["unresolved"]) for e in case["endpoints"])
        require(ends == [(0.18, 0, 0), (0.215, k, 0)], f"{k} movers at 180/215 mm")
        timing = case["timings"]["reuse_incremental_total"]
        samples = timing["samples"]
        require(len(samples) == data["reps"] >= 2 and all(math.isfinite(x) and x >= 0 for x in samples),
                f"{k} movers, invalid timing samples")
        # Inclusive quantiles interpolate linearly at (n - 1) * p.
        p50, p95 = median(samples), quantiles(samples, n=20, method="inclusive")[-1]
        require(math.isclose(p50, timing["p50"]) and math.isclose(p95, timing["p95"]),
                f"{k} movers, inconsistent P50/P95")
        results.append(f"k={k} {p50:.3f}/{p95:.3f}")
    return "Layout | 180/215 mm endpoints OK | reused incremental P50/P95 (ms) | " + ", ".join(results)


def precision(data):
    cases = data["cases"]
    expected = [(faces, gap) for faces in (12, 192) for gap in (24999, 25000, 25001)]
    require(sorted((c["faces_per_mesh"], c["reference_um"]) for c in cases) == expected
            and data["required_m"] == 0.025 and data["abs_tol_m"] == 1e-9,
            "expected both meshes and all three gaps at 25 mm")
    for case in cases:
        gap = case["reference_um"] / 1e6
        margin = gap - data["required_m"]
        for method in ("first", "reuse", "brute"):
            row = case["phases"][method]
            label = f"{case['reference_um']} um, {method}"
            require(abs(row["gap_m"] - gap) <= 1e-12, f"{label} gap")
            if method != "brute":
                require(row["verdict"] == ("BLOCKED" if margin < 0 else "CLEAR")
                        and abs(row["margin_m"] - margin) <= 1e-12
                        and 0 <= row["width_m"] <= data["abs_tol_m"], f"{label} decision")
    return "Precision | 12/192 faces | 24999/25000/25001 um | BLOCKED/CLEAR/CLEAR"


def dense(data):
    rows = data["rows"]
    expected = [(n, k) for n in (16, 64, 256, 10000) for k in (0, 100 if n == 10000 else n)]
    require(sorted((r["objects"], r["moved"]) for r in rows) == expected, "incomplete dense cases")
    for row in rows:
        n, k = row["objects"], row["moved"]
        # Only the k clustered cubes overlap. All other cubes are separated.
        count = math.comb(k, 2)
        require(row["possible_pairs"] == math.comb(n, 2)
                and row["expected_pairs"] == row["candidates"] == row["evaluated"] == row["violations"] == count,
                f"{n} cubes, {k} clustered, expected {count} pairs")
        if n == 256:
            require(row["scope"] == "scan_only" and row["evidence"] is None, "256 cubes scan scope")
        else:
            details = row["evidence"]
            require(row["scope"] == "full" and details["pending"] == 0 and details["positive_count"] == count,
                    f"{n} cubes, {k} clustered, incomplete volume records")
    largest = max(rows, key=lambda r: (r["objects"], r["moved"]))
    return (f"Static | {len(rows)} cube cases | {largest['moved']} of {largest['objects']} clustered"
            f" | {largest['violations']} overlapping pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    print(__doc__)
    for name, check in [("layout", layout), ("precision", precision), ("dense", dense)]:
        path = args.directory / f"{name}.json"
        try:
            print(check(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            parser.error(f"{path.name} | {error}")


if __name__ == "__main__":
    main()
