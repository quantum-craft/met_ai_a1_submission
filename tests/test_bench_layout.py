"""Small analytic endpoint benchmark checks, independent of measured speed."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import bench_layout as bench
from fabclash import shapes


def _pair():
    scene = bench.fc.Scene()
    mesh = scene.add_mesh(bench.fc.Mesh(*shapes.box()))
    scene.set_rule(0, 0, .01)
    for x in (0., 1.2):
        scene.add_instance(mesh, shapes.xform((x, 0., 0.)))
    scene.check_all()
    return scene


def test_both_endpoints_match_reference_and_count_all_samples():
    scene = _pair()
    data = bench.compare(scene, [0], reps=2, warmup=1)
    assert data["before"] == 0
    assert [row["violations"] for row in data["endpoints"]] == [0, 1]
    assert all(row["unresolved"] == 0 for row in data["endpoints"])
    assert all(len(t["samples"]) == 2 for t in data["timings"].values())
    assert scene.num_clashes == 0
    assert scene.transform(0)[0, 3] == 0
    assert data["timings"]["reuse_full_total"]["p95"] >= 0
    with pytest.raises(ValueError):
        bench.compare(scene, [0, 0], reps=1)


def test_checks_include_poses_and_unmatched_rows(monkeypatch):
    scene = _pair()
    with pytest.raises(RuntimeError, match="pose"):
        bench._verify((scene, [], {}), [1], np.array([np.eye(4)]))
    original = bench._step

    def broken(base, work, ids, poses, opts):
        target, rows, phases = original(base, work, ids, poses, opts)
        return target, [] if work is None else rows, phases

    monkeypatch.setattr(bench, "_step", broken)
    with pytest.raises(RuntimeError, match="mismatch"):
        bench.compare(scene, [0], reps=1, warmup=0)
