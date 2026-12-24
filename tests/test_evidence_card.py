"""Use the real measurement rows without importing any Kit components."""
from pathlib import Path
import sys

import pytest
import fabclash as fc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
import controller  # noqa: E402
import inspection  # noqa: E402
import presentation as present  # noqa: E402


def test_submicron_gap_text_does_not_round_to_contact():
    assert present.display_gap(0.) == "0.000 mm"
    assert present.display_gap(.01) == "10.000 mm"
    assert present.display_gap(.00000025) == "0.25 um"
    assert present.display_gap(-.00000001, signed=True) == "-0.01 um"
    assert present.display_gap(.00000001, signed=True) == "+0.01 um"


@pytest.fixture(scope="module")
def inspector():
    demo = controller.Demo(keep_geometry=True)
    demo.open("injected")
    return inspection.Inspector(demo)


@pytest.fixture(scope="module")
def plant(inspector):
    return {r["a"]: inspection.selected(inspector.snapshot, r)[1] for r in inspector.scan()["rows"]}


def test_selected_region_keeps_total_and_follows_verified_interior(plant):
    stair = plant[11496]
    assert len(stair["regions"]) == 3
    for i, region in enumerate(stair["regions"]):
        card = present.evidence_card(stair, i)
        assert len(card["location"]) == 1
        assert card["title"] == "#11496 Stair  /  #13692 Machine"
        assert card["status"] == "BLOCKED"
        assert card["metric_label"] == "Total material overlap"
        assert card["metric"] == "880.659 L"
        assert card["secondary"] == f"Region {i+1} of 3    {present.volume(region['overlap_m3'])}"
        assert present.xyz(card["location"][0]) == present.xyz(region["point_m"])
    zone = present.evidence_card(plant[15231])
    assert "reserved space" in zone["metric_label"] and zone["metric"] == "320.000 L"


def test_shortfall_and_thin_overlap_bound_are_distinct(plant):
    riser = present.evidence_card(plant[420])
    assert riser["metric"] == "10.000 mm"
    assert "Short 15.000 mm" in riser["secondary"]
    assert list(map(present.xyz, riser["location"])) == [
        "21.000000 / 4.250000 / 11.250000", "21.000000 / 4.240000 / 11.250000"]
    touch = present.evidence_card(plant[13625])
    assert touch["status"] == "BLOCKED" and touch["metric_label"] == "Contact gap"
    assert "Short 100.000 mm" in touch["secondary"]
    assert "Upper bound" in touch["note"]
    assert str(plant[13625]["volume_upper_m3"]) in touch["note"]


@pytest.mark.parametrize("um,verdict,delta", [
    (24999, "BLOCKED", "-1.000"), (25000, "CLEAR", "+0.000"), (25001, "CLEAR", "+1.000")])
def test_micrometre_boundary(um, verdict, delta):
    _, sn, report = inspection.column(um)
    _, row = inspection.selected(sn, report)
    card = present.evidence_card(row)
    assert card["status"] == verdict
    assert card["metric"] == f"{um/1000:.3f} mm"
    assert card["secondary"] == f"Required 25 mm    Margin {delta} um"
    assert len(card["location"]) == 2


def test_measurement_only_and_unverified_witnesses(inspector):
    sn = inspector.snapshot
    _, pair = inspection.selected(sn, fc.measure_interference(sn, 0, 1))
    excluded = present.evidence_card(pair)
    assert excluded["status"] == "NOT_APPLICABLE"
    assert "Measurement only" in excluded["note"] and excluded["secondary"] == ""
    # A direct query has no plant policy row to establish a confirmed shortfall.
    _, row = inspection.selected(sn, fc.measure_interference(sn, 13625, 13703))
    assert row["pa_m"] is not None
    review = present.evidence_card(row)
    assert review["status"] == "REVIEW" and review["metric"] == "Unavailable"
    assert review["location"] == ()
    assert review["secondary"] == "Subresolution overlap" and "Upper bound" in review["note"]
    pending = present.evidence_card(dict(a=1, b=2))
    assert pending["status"] == "PENDING" and pending["metric"] == "Unavailable"
