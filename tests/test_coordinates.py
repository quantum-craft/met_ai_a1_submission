"""Exact coordinate input and key semantics, without loading a graphics toolkit."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "interview"))
from coordinates import Coordinates, MAX_OFFSET_UM, STEPS_UM  # noqa: E402


def test_mm_and_micrometre_fields_share_one_integer_target():
    c = Coordinates((125_000, -40_000, 5_000))
    assert c.parse((" +.001 mm", "-1234 µm", "25.0000")) == (.001, -1.234, 25.)
    assert c.um == (1, -1234, 25_000)
    assert c.texts() == ("0.001", "-1.234", "25.000")
    assert c.texts(world=True) == ("125000.001", "-40001.234", "5025.000")
    assert c.parse(("125000002um", "-40000001 μm", "5000 mm"), world=True) == (.002, -.001, 0.)
    assert c.world_mm == (125000.002, -40000.001, 5000.)


def test_world_roundtrip_preserves_unrounded_home_and_offset():
    home = (132400.1234567, -1.2355, .0005)
    c = Coordinates(home)
    assert c.texts(world=True) == ("132400.123", "-1.236", "0.001")
    assert c.parse(c.texts(world=True), world=True) == (0., 0., 0.)
    assert c.world_mm == home
    c.set_mm((.0005, -.0005, -1.0005))
    assert c.um == (1, -1, -1001)
    for _ in range(10):
        c.parse(c.texts(True), True)
        c.parse(c.texts())
    assert c.home_mm == home and c.um == (1, -1, -1001)
    assert c.world_mm == (home[0] + .001, home[1] - .001, home[2] - 1.001)


def test_invalid_fields_never_apply_the_other_axes():
    c = Coordinates((0, 0, 0))
    c.um = (1, 2, 3)
    for bad in ("", "nan", "Inf", "-1e309", "--1", "1m", "1,000", ".", "1 2 mm", ".1 um", None,
                "0.0001", "2.000000000000000000000000000001", "-1000000.001", "1000000001um"):
        with pytest.raises(ValueError, match="Z"):
            c.parse(("20", "30", bad))
        assert c.um == (1, 2, 3)
    for bad in ((), ("1", "2"), ("1", "2", "3", "4"), "123"):
        with pytest.raises(ValueError):
            c.parse(bad)
        assert c.um == (1, 2, 3)


def test_numeric_input_requires_three_finite_offsets():
    c = Coordinates((0, 0, 0))
    for bad in (False, None, "1", float("nan"), float("inf"), 10**400, 1e300, 1_000_000.0001):
        with pytest.raises(ValueError):
            c.set_mm((12, bad, 100))
        assert c.um == (0, 0, 0)
    with pytest.raises(ValueError):
        c.um = (12, .5, 100)
    assert c.um == (0, 0, 0)


def test_limit_applies_to_offset_even_when_entering_world_coordinates():
    c = Coordinates((50_000, 0, 0))
    c.parse(("1050000", "-1000000", "0"), world=True)
    assert c.um == (MAX_OFFSET_UM, -MAX_OFFSET_UM, 0)
    for key in ("RIGHT", "DOWN"):
        with pytest.raises(ValueError):
            c.nudge(key)
    with pytest.raises(ValueError):
        c.parse(("1050000.001", "0", "0"), world=True)
    assert c.um == (MAX_OFFSET_UM, -MAX_OFFSET_UM, 0)


def test_all_step_sizes_repeats_and_shift_are_exact():
    c = Coordinates((0, 0, 0))
    assert c.step_um == 1_000 and c.lock is None
    assert STEPS_UM == (1_000_000, 100_000, 10_000, 1_000, 100, 10, 1)
    for step in STEPS_UM:
        c.step_um = step
        assert c.nudge("RIGHT") and c.nudge("DOWN", shift=True) and c.nudge("PAGE_UP")
        assert c.um == (step, -10 * step, step)
        assert c.nudge("LEFT") and c.nudge("UP", shift=True) and c.nudge("PAGE_DOWN")
        assert c.um == (0, 0, 0) and c.step_um == step
    for bad in (0, -1, 2, .1, True):
        with pytest.raises(ValueError):
            c.step_um = bad
    assert c.step_um == 1
    for _ in range(1000):
        c.nudge("LEFT")
    assert c.mm == (-1., 0., 0.)
    for _ in range(1000):
        c.nudge("RIGHT")
    assert c.um == (0, 0, 0)


def test_axis_lock_and_unlock():
    c = Coordinates((0, 0, 0))
    for index, axis in enumerate("XYZ"):
        assert c.toggle(axis) == axis
        for key in ("DOWN", "UP", "PAGE_DOWN", "PAGE_UP", "ENTER", "Z"):
            assert not c.nudge(key)
        assert c.nudge("RIGHT") and c.mm[index] == 1
        assert c.nudge("LEFT") and c.um == (0, 0, 0)
        assert c.toggle(axis) is None
    c.toggle("Y")
    assert c.toggle("Z") == "Z"
    with pytest.raises(ValueError):
        c.toggle("XY")
    assert c.lock == "Z"


def test_slider_sync_requires_the_exact_signed_rail_and_range():
    c = Coordinates((0, 0, 0))
    plus, minus = (1, 0, 0), (-1, 0, 0)
    assert c.rail_mm(plus, 1_000) == c.rail_mm(minus, 1_000) == 0
    c.set_mm((215., 0, 0))
    assert c.rail_mm(plus, 1_000) == 215
    assert c.rail_mm(minus, 1_000) is None
    c.set_mm((-900., 0, 0))
    assert c.rail_mm(minus, 900) == 900
    assert c.rail_mm(minus, 899.999) is None
    c.um = (-900_000, 1, 0)
    assert c.rail_mm(minus, 1_000) is None
    assert c.um == (-900_000, 1, 0)
