"""Time complete Mesh construction and a separate warm query on grid assets.

Run the same command on each build. Timings include the Python binding, BVH,
topology and bounds. They exclude data creation and mesh destruction.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from common import fc, machine


def grids(n):
    i, j = np.indices((n + 1, n + 1))
    v = np.column_stack((i.ravel(), j.ravel(), np.zeros(i.size))) * 0.25
    start = np.arange(i.size).reshape(i.shape)[:-1, :-1].ravel()
    tri = (start[:, None] + np.array([0, n + 1, n + 2, 0, n + 2, 1])).reshape(-1, 3)
    soup = v[tri].reshape(-1, 3)
    faces = np.arange(len(soup)).reshape(-1, 3)
    yield "soup_scaled", soup * 1.00000012, faces
    yield "soup_grid", soup, faces
    v += np.random.default_rng(23).uniform(-0.01, 0.01, v.shape)
    yield "indexed_f64", v, tri
    yield "indexed_f32_f64", v.astype(np.float32).astype(np.float64), tri


def measure(n, name, xyz, faces, reps):
    # This triangle projects inside the first cell, away from its diagonal.
    probe = fc.Mesh(np.array([[0.16, 0.03, 1.0], [0.21, 0.03, 1.0], [0.16, 0.07, 1.0]]),
                    np.array([[0, 1, 2]]))
    eye = np.eye(4)
    build_ms, query_us = [], []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        mesh = fc.Mesh(xyz, faces)
        build_ms.append((time.perf_counter_ns() - t0) / 1e6)
        assert mesh.num_verts == (n + 1) ** 2 and mesh.num_tris == 2 * n * n
        assert not mesh.closed and mesh.num_components == 1
        q = fc.pair_distance(mesh, eye, probe, eye, certify=True)
        # On a perturbed grid a neighbouring triangle can be higher and closer.
        assert 0 <= q["ta"] < len(faces) and q["tb"] == 0 and abs(q["dist"] - 1.0) <= 0.010001
        if name.startswith("soup"):
            assert q["ta"] == 0 and abs(q["dist"] - 1.0) < 1e-12
        t0 = time.perf_counter_ns()
        for _ in range(100):
            fc.pair_distance(mesh, eye, probe, eye, certify=True)
        query_us.append((time.perf_counter_ns() - t0) / 100_000)
        del mesh
    return dict(n=n, layout=name, input_vertices=len(xyz), triangles=len(faces),
                welded_vertices=(n + 1) ** 2, build_ms=build_ms, query_us=query_us,
                median_build_ms=statistics.median(build_ms), median_query_us=statistics.median(query_us),
                gap_m=q["dist"], triangle_ids=[q["ta"], q["tb"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    details = machine()
    rows = []
    for case in grids(8):
        measure(8, *case, 1)
    for size in (60, 120):
        for case in grids(size):
            row = measure(size, *case, args.reps)
            rows.append(row)
            print(f"{size:3} {row['layout']:16} build {row['median_build_ms']:9.3f} ms"
                  f"  query {row['median_query_us']:8.3f} us", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(machine=details, cases=rows), indent=2), encoding="utf-8")
