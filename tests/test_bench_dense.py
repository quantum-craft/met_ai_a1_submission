"""Independent analytical controls for the fixed-density benchmarks."""
import json

import numpy as np
import pytest

from bench import bench_dense as dense


@pytest.mark.parametrize("moved, hits", [(0, 0), (4, 6), (8, 28)])
def test_density_contract(moved, hits):
    row = dense.run_case(8, moved, reps=1)
    assert row["candidates"] == row["evaluated"] == row["violations"] == hits
    assert row["evidence"]["positive_count"] == hits
    assert row["evidence"]["pending_fraction"] == (0 if hits else None)
    assert row["timings_ms"]["scan_to_json"]["p50"] >= row["timings_ms"]["scan_and_details"]["p50"]
    json.dumps(row, allow_nan=False)


def test_native_only_does_not_claim_measurements():
    row = dense.run_case(12, 12, reps=1, details=False)
    assert row["scope"] == "scan_only" and row["evidence"] is None
    assert row["violations"] == 66 and "scan_and_details" not in row["timings_ms"]


def test_analytical_checks_reject_corrupt_export():
    centres, expected = dense.layout(8, 4, 33)
    repeat, _ = dense.layout(8, 4, 33)
    np.testing.assert_array_equal(centres, repeat)
    overlap = np.max(np.abs(centres[:, None, :] - centres), axis=-1) < 1.
    assert set(zip(*np.where(np.triu(overlap, 1)))) == expected
    report = dense.fc.plant_details(dense.fc.measurement_snapshot(dense.build(centres)))
    dense.verify(report, centres, expected)
    row = report["rows"][0]
    for key, value, error in (("a", row["b"], "pair set"), ("point_m", [1., 0., 0.], "location"),
                              ("overlap_m3", 0., "volume")):
        old, row[key] = row[key], value
        with pytest.raises(RuntimeError, match=error):
            dense.verify(report, centres, expected)
        row[key] = old
