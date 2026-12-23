"""Welding changes topology only for equal positions. Timing is in bench_welding.py."""
import numpy as np
import pytest

import fabclash as fc
from fabclash import shapes


def _soup(v, t):
    vertices = v[t].reshape(-1, 3)
    return vertices, np.arange(len(vertices), dtype=np.uint32).reshape(-1, 3)


def test_repeated_vertices_and_both_signs_of_zero_close_a_grid_box():
    v, t = shapes.box(center=(0.5, 0.5, 0.5), subdiv=8)
    vertices, faces = _soup(v, t)
    # Export each triangle independently, with mixed +/-0 for shared corners.
    zeros = vertices == 0
    vertices[zeros] = np.where(np.arange(zeros.sum()) % 2, -0.0, 0.0)
    assert 0 < np.signbit(vertices).sum() < zeros.sum()
    m = fc.Mesh(vertices, faces)
    assert m.closed and m.num_components == 1
    assert m.num_verts == len(v) == 9**3 - 7**3
    assert m.num_tris == len(t) == 12 * 8**2


def test_welding_preserves_a_real_subnanometre_gap():
    # Binary-exact width and offset, much smaller than a 1 nm welding grid.
    gap = 2.0**-34
    left = shapes.box(center=(-0.5, 0, 0))
    right = shapes.box(center=(0.5 + gap, 0, 0))
    joined = fc.Mesh(*_soup(*shapes.merge([left, right])))
    assert joined.closed and joined.num_components == 2 and joined.num_verts == 16
    eye = np.eye(4)
    q = fc.pair_distance(fc.Mesh(*left), eye, fc.Mesh(*right), eye, certify=True)
    assert q["dist"] == pytest.approx(gap, abs=1e-15)
    assert np.linalg.norm(q["pa"] - q["pb"]) == pytest.approx(gap, abs=1e-15)


@pytest.mark.parametrize("roundtrip", [False, True])
def test_grid_triangle_ids_are_input_rows_even_after_welding_and_bvh_sort(roundtrip):
    v, t = shapes.box(center=(0.5, 0.5, 0.5), subdiv=8)
    if roundtrip:
        # Perturb shared vertices before the roundtrip. The input now has many
        # trailing zero mantissa bits and duplicates from exporting each face.
        v = v + np.random.default_rng(23).uniform(-0.001, 0.001, v.shape)
        v = v.astype(np.float32).astype(np.float64)
    faces = np.random.default_rng(42).permutation(t)
    indexed = fc.Mesh(v, faces)
    soup = fc.Mesh(*_soup(v, faces))
    assert soup.closed and indexed.closed and soup.num_verts == indexed.num_verts == len(v)
    # Pick a point interior to a single triangle on the top face. A small
    # triangle directly above that point has this unique nearest *face*.
    top = np.flatnonzero(np.all(v[faces, 2] > 0.99, axis=1))
    target = int(top[len(top) // 2])
    centre = v[faces[target]].mean(axis=0)
    probe = fc.Mesh(centre + [[0, 0, 0.01], [0.001, 0, 0.01], [0, 0.001, 0.01]],
                    np.array([[0, 1, 2]]))
    eye = np.eye(4)
    reference = fc.pair_distance_brute(indexed, eye, probe, eye)
    assert reference["ta"] == target
    for mesh in (soup, indexed):
        q = fc.pair_distance(mesh, eye, probe, eye, certify=True)
        assert (q["ta"], q["tb"]) == (target, 0)
        assert q["dist"] == pytest.approx(reference["dist"], abs=1e-13)
