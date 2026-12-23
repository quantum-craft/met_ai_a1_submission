"""End-to-end checks of the full policy export and its independent verifier."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from bench.verify_details import verify
import fabclash as fc
from fabclash import fab


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def injected():
    from fabclash.detail import plant_details

    model = fab.make_fab(**fab.SIZES["L"])
    fab.inject_violations(model)
    snap = fc.measurement_snapshot(model.build(), model=model, scene_id="injected",
                                  strict=False, assembly_meshes=range(len(model.meshes)))
    data = json.loads(json.dumps(plant_details(snap), allow_nan=False))
    verify(data, model)
    return data, model


def test_cli_export_and_bad_file_exit(injected, tmp_path):
    data, model = injected
    cmd = [sys.executable, "-B", str(ROOT / "examples/interview/console.py"), "details", "--json"]
    raw = subprocess.check_output(cmd)
    exported = json.loads(raw)
    verify(exported, model)
    api = {(r["a"], r["b"]): r for r in data["rows"]}
    for r in exported["rows"]:
        reference = api[r["a"], r["b"]]
        for key in ("overlap_m3", "surface_gap_m", "shortfall_m"):
            if reference[key] is None:
                assert r[key] is None
            else:
                assert r[key] == pytest.approx(reference[key], abs=1e-9, rel=0)

    path = tmp_path / "details.json"
    check = [sys.executable, "-B", str(ROOT / "bench/verify_details.py"), str(path)]
    path.write_text(json.dumps(exported), encoding="utf-16")
    assert b"PASS 12" in subprocess.check_output(check)
    exported["rows"][0]["overlap_m3"] = -1.
    path.write_text(json.dumps(exported), encoding="utf-8")
    failed = subprocess.run(check, capture_output=True)
    assert failed.returncode != 0 and b"FAIL" in failed.stderr


@pytest.mark.parametrize("corruption", [
    "duplicate", "classification", "riser_volume", "stair_regions", "off_surface",
    "outside_riser", "shortfall", "revision", "nan", "incomplete", "unit", "volume_bound",
])
def test_corrupt_output_must_fail(injected, corruption):
    original, model = injected
    data = deepcopy(original)
    index = {r["a"]: r for r in data["rows"]}
    if corruption == "duplicate":
        data["rows"].append(data["rows"][0])
    elif corruption == "classification":
        index[15231]["status"] = "clearance"
    elif corruption == "riser_volume":
        index[220]["overlap_m3"] += 1e-5
    elif corruption == "stair_regions":
        index[11496]["regions"].pop()
    elif corruption == "outside_riser":
        # Still in the intersection AABB, outside the radius 0.1 m pipe.
        index[220]["point_m"] = [18.096, 4.596, 5.625]
    elif corruption == "off_surface":
        # Keep the reported distance exactly the same.
        for field in ("pa_m", "pb_m"):
            index[420][field][0] += 10.
    elif corruption == "shortfall":
        index[12579]["shortfall_m"] = 0.
    elif corruption == "revision":
        index[13616]["revision"] += 1
    elif corruption == "nan":
        index[11496]["point_m"][0] = float("nan")
    elif corruption == "incomplete":
        data["complete"] = False
    elif corruption == "unit":
        data["units"]["volume"] = "cm3"
    elif corruption == "volume_bound":
        index[13625].update(overlap_m3=None, volume_upper_m3=1.)
    with pytest.raises(ValueError):
        verify(data, model)
