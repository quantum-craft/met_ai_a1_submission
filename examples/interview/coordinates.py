"""Coordinate entry and key steps for the Move panel, independent of Kit.

Only displacements are on a micrometre grid. The editor still applies them to
each original FP64 pose. World fields show the home rounded for display plus
the displacement, so applying unchanged fields never moves a non-grid home.
"""
from decimal import Decimal, ROUND_HALF_UP
import math
from numbers import Integral, Real
import re


STEPS_UM = (1_000_000, 100_000, 10_000, 1_000, 100, 10, 1)
MAX_OFFSET_UM = 1_000_000_000  # UI travel limit per axis, independent of the slider.
_AXES = ("X", "Y", "Z")
_KEYS = {
    "LEFT": (0, -1), "RIGHT": (0, 1),
    "DOWN": (1, -1), "UP": (1, 1),
    "PAGE_DOWN": (2, -1), "PAGE_UP": (2, 1),
}
_FIELD = re.compile(r"([+-]?)([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*(mm|um|µm|μm)?")


def _triple(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Expected three coordinates")
    try:
        x, y, z = values
    except (ValueError, TypeError) as exc:
        raise ValueError("Expected three coordinates") from exc
    return x, y, z


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Expected a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("Number out of range") from exc
    if not math.isfinite(result):
        raise ValueError("Expected a finite number")
    return result


def _nearest_um(mm):
    # Round at mouse / display boundaries only, including negative half steps.
    return int(Decimal(str(mm)).scaleb(3).to_integral_value(rounding=ROUND_HALF_UP))


def _field_um(text, axis):
    # Parse decimal digits exactly. Reject sub-micrometre input, even if the
    # offending digit would be rounded away by conversion to binary64.
    match = _FIELD.fullmatch(text.strip().lower()) if isinstance(text, str) and len(text) <= 64 else None
    if not match:
        raise ValueError(f"{axis}: enter a decimal in mm or um")
    sign, value, unit = match.groups()
    whole, _, fraction = value.partition(".")
    places = 3 if unit in (None, "mm") else 0
    if fraction[places:].strip("0"):
        raise ValueError(f"{axis}: minimum increment is 0.001 mm (1 um)")
    count = int((whole or "0") + fraction[:places].ljust(places, "0"))
    return -count if sign == "-" else count


def _display_mm(um):
    whole, fraction = divmod(abs(um), 1_000)
    return f"{'-' if um < 0 else ''}{whole}.{fraction:03d}"


class Coordinates:
    """One target expressed as signed integer micrometres from the subject's home."""

    def __init__(self, home_mm):
        self.home_mm = tuple(_number(v) for v in _triple(home_mm))
        self._display_home = tuple(_nearest_um(v) for v in self.home_mm)
        self._um = (0, 0, 0)
        self.step_um = 1_000
        self.lock = None

    @property
    def um(self):
        return self._um

    @um.setter
    def um(self, values):
        xyz = _triple(values)
        for axis, value in zip(_AXES, xyz):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{axis}: expected whole micrometres")
            if not -MAX_OFFSET_UM <= int(value) <= MAX_OFFSET_UM:
                raise ValueError(f"{axis}: offset exceeds +/- {MAX_OFFSET_UM // 1000:,} mm from home")
        self._um = tuple(int(n) for n in xyz)

    @property
    def mm(self):
        return tuple(u / 1_000 for u in self.um)

    @property
    def world_mm(self):
        return tuple(home + delta for home, delta in zip(self.home_mm, self.mm))

    def set_mm(self, xyz):
        """Snap an absolute offset from home, never a sequence of mouse increments."""
        offsets = tuple(_number(v) for v in _triple(xyz))
        if any(abs(v) > MAX_OFFSET_UM / 1_000 for v in offsets):
            raise ValueError(f"Offset exceeds +/- {MAX_OFFSET_UM // 1000:,} mm from home")
        self.um = tuple(_nearest_um(v) for v in offsets)
        return self.mm

    def parse(self, texts, world=False):
        """Apply three fields atomically. Omitted units mean millimetres."""
        values = tuple(_field_um(t, axis) for t, axis in zip(_triple(texts), _AXES))
        if world:
            values = tuple(v - h for v, h in zip(values, self._display_home))
        self.um = values
        return self.mm

    def texts(self, world=False):
        origin = self._display_home if world else (0, 0, 0)
        return tuple(_display_mm(h + u) for h, u in zip(origin, self.um))

    def rail_mm(self, axis, limit):
        """A rail can reflect the target only if it represents the entire offset."""
        direction = tuple(_number(v) for v in _triple(axis))
        if not math.isclose(math.hypot(*direction), 1.0, rel_tol=1e-12):
            return None
        mm = self.mm
        distance = sum(x * a for x, a in zip(mm, direction))
        if not 0 <= distance <= _number(limit):
            return None
        if any(abs(x - a * distance) > 1e-9 for x, a in zip(mm, direction)):
            return None
        return distance

    @property
    def step_um(self):
        return self._step_um

    @step_um.setter
    def step_um(self, value):
        if isinstance(value, bool) or not isinstance(value, Integral) or int(value) not in STEPS_UM:
            raise ValueError("Choose a supported step from 0.001 to 1000 mm")
        self._step_um = int(value)

    def toggle(self, axis):
        if axis not in _AXES:
            raise ValueError("Expected X, Y or Z")
        self.lock = None if self.lock == axis else axis
        return self.lock

    def nudge(self, key, shift=False):
        if key not in _KEYS:
            return False
        index, sign = _KEYS[key]
        if self.lock is not None:
            if key not in ("LEFT", "RIGHT"):
                return False
            index = _AXES.index(self.lock)
        goal = list(self.um)
        goal[index] += sign * self.step_um * (10 if shift else 1)
        self.um = goal
        return True
