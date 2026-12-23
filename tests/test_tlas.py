"""Dynamic top-level tree: structural invariants, balance, and query == brute force
under long random sequences of insert / update / remove."""
import math

import numpy as np

import fabclash as fc


def _brute(boxes, qlo, qhi):
    out = []
    for item, (_, lo, hi) in boxes.items():
        if np.all(lo <= qhi) and np.all(hi >= qlo):
            out.append(item)
    return sorted(out)


def test_random_edit_sequence():
    rng = np.random.default_rng(5)
    tree = fc.DynamicTree()
    boxes = {}  # item -> [proxy, lo, hi]
    next_item = 0
    n_queries = 0
    for step in range(8000):
        r = rng.random()
        if r < 0.40 or len(boxes) < 30:
            c = rng.uniform(-100, 100, 3) * np.array([1.0, 1.0, 0.15])
            h = rng.uniform(0.05, 3.0, 3)
            if rng.random() < 0.02:  # the occasional floor-sized object
                h = np.array([80.0, 60.0, 0.4])
            proxy = tree.insert(c - h, c + h, next_item)
            boxes[next_item] = [proxy, c - h, c + h]
            next_item += 1
        elif r < 0.85:
            item = int(rng.choice(list(boxes.keys())))
            proxy, lo, hi = boxes[item]
            d = rng.normal(0, rng.choice([0.01, 1.0, 50.0]), 3)
            boxes[item] = [proxy, lo + d, hi + d]
            tree.update(proxy, lo + d, hi + d)
        else:
            item = int(rng.choice(list(boxes.keys())))
            tree.remove(boxes.pop(item)[0])
        if step % 400 == 399:
            assert tree.validate()
            assert tree.size == len(boxes)
            for _ in range(40):
                c = rng.uniform(-110, 110, 3) * np.array([1.0, 1.0, 0.15])
                h = rng.uniform(0.0, 20.0, 3)
                assert sorted(tree.query(c - h, c + h)) == _brute(boxes, c - h, c + h)
                n_queries += 1
    assert tree.validate()
    n = len(boxes)
    assert tree.height <= 2.0 * math.log2(n) + 4, (tree.height, n)
    print(f"\n[tlas random] items={n} height={tree.height} (log2 n = {math.log2(n):.1f}) cost={tree.cost():.1f} queries={n_queries}")


def test_sorted_insertion_stays_balanced():
    """Sorted input is the worst case for naive incremental trees (it degenerates into
    a list); the rotations must keep the height logarithmic."""
    tree = fc.DynamicTree()
    n = 20000
    for i in range(n):
        lo = np.array([i * 1.0, 0.0, 0.0])
        tree.insert(lo, lo + 0.8, i)
    assert tree.validate()
    assert tree.height <= 2.0 * math.log2(n) + 4, tree.height
    hits = tree.query(np.array([100.1, 0.1, 0.1]), np.array([103.5, 0.2, 0.2]))
    assert sorted(hits) == [100, 101, 102, 103]
    print(f"\n[tlas sorted] items={n} height={tree.height} (log2 n = {math.log2(n):.1f})")


def test_touching_boxes_are_reported():
    """Boxes that merely share a face must overlap in the broad phase (closed intervals):
    resting contact starts here."""
    tree = fc.DynamicTree()
    tree.insert(np.zeros(3), np.ones(3), 7)
    assert tree.query(np.array([1.0, 0.0, 0.0]), np.array([2.0, 1.0, 1.0])) == [7]
    assert tree.query(np.array([1.0 + 1e-12, 0.0, 0.0]), np.array([2.0, 1.0, 1.0])) == []
