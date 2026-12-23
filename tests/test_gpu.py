"""The batch pair filter (float32) and its CUDA implementation.

What has to hold:
  * the filter never clears a pair that violates its rule, not even in the configurations
    float32 resolves worst (long, nearly parallel edges; objects far from the origin);
  * the GPU computes bit for bit what the host's float32 reference computes;
  * the plant-wide check gives the same result with or without the filter.
"""
from collections import Counter

import numpy as np
import pytest

import fabclash as fc
from fabclash import fab, shapes
from helpers import assert_same_clashes, clash_map

WORLD = shapes.xform((1234.5, -987.25, 55.125), (0.3, -0.2, 1.1))


def _flags(d):
    return {(int(a), int(b)): int(f) for a, b, f in zip(d["a"], d["b"], d["flags"])}


@pytest.fixture(scope="module")
def gpu():
    if not fc.has_cuda:
        pytest.skip("built without CUDA")
    try:
        return fc.Gpu()
    except RuntimeError as e:  # no device in this machine
        pytest.skip(str(e))


def _scenes():
    clean = fab.make_fab(**fab.SIZES["S"])
    dirty = clean.copy()
    fab.perturb(dirty, 0.15)
    yield "clean plant", clean.build()
    yield "plant with 15% of the movable objects displaced", dirty.build()
    yield "the same plant far from the origin and rotated", dirty.build(world=WORLD)
    yield "random soup", fab.make_soup(2500, 4.0, 2.0, seed=3).build()


def beam_scene(n, required, seed, gap_range=(0.2, 1.0), world=None, offset=0.0):
    """n pairs of knife edges (boxes turned 45 degrees about their long axis) crossing at
    angles between 1e-7 and 1e-1 rad with a gap of gap_range * required.  Returns the
    scene and, per pair, (id_a, id_b, mesh, xf_a, xf_b)."""
    rng = np.random.default_rng(seed)
    s = fc.Scene()
    s.set_rule(0, 0, required, fc.Policy.CHECK)
    meshes, info = {}, []
    w = 0.1
    r = w / np.sqrt(2.0)
    R45 = shapes.xform(rpy=(np.pi / 4, 0, 0))
    off = np.array([offset, offset, offset])
    for k in range(n):
        L = float(rng.choice([2.0, 20.0, 50.0]))
        if L not in meshes:
            V, T = shapes.box((L, w, w), center=tuple(off))
            mesh = fc.Mesh(V, T)
            meshes[L] = (s.add_mesh(mesh), mesh)
        mid, mesh = meshes[L]
        theta = 10 ** rng.uniform(-7, -1)
        gap = required * rng.uniform(*gap_range)
        cx, sb = rng.uniform(-0.45, 0.45, 2) * L
        cell = np.array([200.0 * (k % 100), 200.0 * (k // 100), 0.0])
        d = np.array([np.cos(theta), np.sin(theta), 0.0])
        XA = shapes.xform(t=cell) @ R45 @ shapes.xform(t=-off)
        XB = shapes.xform(t=cell + np.array([cx, 0.0, 2 * r + gap]) + sb * d) @ shapes.rot_z(theta) @ R45 @ shapes.xform(t=-off)
        if world is not None:
            XA, XB = world @ XA, world @ XB
        info.append((s.add_instance(mid, XA, 0), s.add_instance(mid, XB, 0), mesh, XA, XB))
    return s, info


CASES = [
    ("2 mm rule", dict(required=0.002, seed=1)),
    ("50 mm rule", dict(required=0.05, seed=2)),
    ("just inside the limit", dict(required=0.05, seed=3, gap_range=(0.99, 1.0))),
    ("mesh 300 m from its own origin", dict(required=0.002, seed=5, offset=300.0)),
    ("plant far from the world origin", dict(required=0.002, seed=6, world=WORLD)),
]


@pytest.mark.parametrize("name,kw", CASES, ids=[c[0] for c in CASES])
def test_filter_never_clears_a_violation_on_nearly_parallel_edges(name, kw):
    n = 1500
    s, info = beam_scene(n, **kw)
    o = fc.Options()
    flags = _flags(s.filter_flags(o))
    need = max(kw["required"] - o.eps_clear, o.eps_touch)
    violating = raw_wrong = 0
    worst = 0.0
    for a, b, mesh, XA, XB in info:
        exact = fc.pair_distance(mesh, XA, mesh, XB)["dist"]
        if exact > need:
            continue
        violating += 1
        assert flags.get((a, b)) == 1, (name, a, b, exact, flags.get((a, b)))  # near; never clear, never dropped
        raw = fc.pair_distance_f32(mesh, XA, mesh, XB)["dist"]
        raw_wrong += raw > need
        worst = max(worst, raw - exact)
    assert violating > n // 2
    print(f"{name}: {violating} violating pairs, none cleared by the filter; the plain float32 distance would have "
          f"cleared {raw_wrong} of them (it is up to {worst * 1e3:.1f} mm too large)")


def test_filter_is_not_uselessly_pessimistic():
    """Pairs that are clear by more than the band must be cleared, or the filter saves nothing."""
    s, info = beam_scene(1500, 0.05, seed=9, gap_range=(1.05, 3.0))
    # make the broad phase keep them: the boxes of two crossing beams overlap in plan, so they are candidates
    flags = _flags(s.filter_flags(fc.Options()))
    cleared = sum(1 for a, b, *_ in info if flags.get((a, b), 0) == 0)
    print(f"clear pairs (gap 1.05 to 3 times the requirement): {cleared} of {len(info)} cleared")
    assert cleared >= 0.95 * len(info)


def test_filtered_check_equals_plain_check():
    for name, s in _scenes():
        s.check_all(fc.Options())
        ref = clash_map(s.clashes())
        for visits in (0, 3, 200):
            st = s.check_all_filtered(fc.Options(), filter_visits=visits)
            assert_same_clashes(clash_map(s.clashes()), ref, tol=0.0, what=f"{name}, filter budget {visits}")
            assert st["filter_clear"] + st["filter_near"] + st["filter_unknown"] == st["candidates"]
        print(f"{name}: {st['candidates']} candidates, {len(ref)} violations; filter cleared {st['filter_clear']}, "
              f"near {st['filter_near']}, no verdict {st['filter_unknown']} (budget 200)")


def test_filter_verdicts_are_sound():
    """Every pair the filter clears really is farther apart than required."""
    for name, s in _scenes():
        o = fc.Options()
        f = s.filter_flags(o)
        cleared = 0
        for a, b, req, flag in zip(f["a"], f["b"], f["required"], f["flags"]):
            if flag != 0:
                continue
            cleared += 1
            a, b = int(a), int(b)
            d = fc.pair_distance(s.mesh(s.mesh_of(a)), s.transform(a), s.mesh(s.mesh_of(b)), s.transform(b),
                                 dmax=float(req) + 1.0, stop=0.0)
            assert (not d["within"]) or d["dist"] > max(float(req) - o.eps_clear, o.eps_touch), (name, a, b, d["dist"], req)
        assert cleared > 0, name


def test_gpu_filter_equals_host_filter_bit_for_bit(gpu):
    for name, s in _scenes():
        for visits in (0, 3, 200):
            host = _flags(s.filter_flags(fc.Options(), filter_visits=visits))
            dev = _flags(s.filter_flags_gpu(gpu, fc.Options(), filter_visits=visits))
            assert host == dev, (name, visits, [k for k in host if host[k] != dev.get(k)][:5])
        print(f"{name}: {len(host)} pairs, verdicts identical ({dict(Counter(host.values()))} at budget 200)")
    for cname, kw in CASES:
        s, _ = beam_scene(1500, **kw)
        assert _flags(s.filter_flags(fc.Options())) == _flags(s.filter_flags_gpu(gpu, fc.Options())), cname


def test_gpu_check_equals_plain_check(gpu):
    for name, s in _scenes():
        s.check_all(fc.Options())
        ref = clash_map(s.clashes())
        for kw in (dict(), dict(filter_visits=3), dict(filter_visits=0), dict(fp64=True)):
            st = s.check_all_gpu(gpu, fc.Options(), **kw)
            assert_same_clashes(clash_map(s.clashes()), ref, tol=0.0, what=f"{name} {kw}")
        print(f"{name}: {st['candidates']} candidates, {len(ref)} violations, identical with the GPU filter "
              f"({gpu.device}, {gpu.mesh_bytes / 1e6:.1f} MB of assets on the device)")


def test_gpu_injected_plant_location_and_magnitude(gpu):
    """Compare both native witnesses and final measurements, including a forced fallback."""
    from bench.verify_details import verify
    from fabclash.detail import detail_rows

    model = fab.make_fab(**fab.SIZES["L"])
    fab.inject_violations(model)
    scene = model.build()
    snapshot = fc.measurement_snapshot(scene, model=model, scene_id="injected",
                                       assembly_meshes=range(len(model.meshes)))
    cpu = scene.check_all()
    raw = fc.clash_table(scene)
    expected = fc.plant_details(snapshot)
    verify(expected, model)  # Includes a containment and a contact with only a volume bound.
    assert expected["bounded_volume_count"] == 1

    for options in ({}, {"filter_visits": 1}, {"fp64": True}):
        stats = scene.check_all_gpu(gpu, **options)
        sent_back = stats["filter_near"] + stats["filter_unknown"]
        assert stats["filter_clear"] + sent_back == stats["candidates"] == cpu["candidates"]
        if "filter_visits" in options:
            assert stats["filter_unknown"] > 0
        # Do not call plant_details again here: its CPU rescan would replace
        # the GPU-assisted inventory. Check the actual returned witnesses,
        # then remeasure those pairs on the same snapshot as the CPU baseline.
        actual = fc.clash_table(scene)
        assert actual == raw, options
        rows = detail_rows(snapshot, actual)
        assert rows == expected["rows"], options
        print(f"{gpu.device} {options}: {stats['candidates']} candidates, "
              f"{stats['filter_clear']} cleared, {sent_back} returned to CPU "
              f"({stats['filter_unknown']} unresolved by filter), "
              f"{len(rows)} identical measured rows including positions and bounds")


def test_gpu_double_precision_filter_is_sound(gpu):
    """The fp64 kernel answers the same question; it may clear more, never a violation."""
    for name, s in _scenes():
        o = fc.Options()
        s.check_all(o)
        cl = s.clashes()
        surface = {(int(a), int(b)) for a, b, st in zip(cl["a"], cl["b"], cl["status"]) if int(st) != int(fc.Status.CONTAINED)}
        f32 = _flags(s.filter_flags_gpu(gpu, o))
        f64 = _flags(s.filter_flags_gpu(gpu, o, fp64=True))
        assert all(f64[k] != 0 for k in surface), name
        assert all(f32[k] != 0 for k in surface), name
        differ = sum(1 for k in f32 if f32[k] != f64[k])
        print(f"{name}: float32 and float64 verdicts differ on {differ} of {len(f32)} pairs")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
