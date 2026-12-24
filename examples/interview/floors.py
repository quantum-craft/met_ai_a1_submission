"""Floor names and suggested whole-object cutaways from committed world boxes."""
from dataclasses import dataclass
from math import inf, nextafter

import numpy as np


def floor_label(model, idx):
    """Only the generated fab declares a storey count and uses zero-based levels."""
    if idx is None or idx < 0:
        return "Unassigned"
    count = model.meta.get("floors")
    if count is not None:
        if idx == count:
            return "Roof"
        if idx < count:
            return f"Level {idx + 1}"
    return f"Floor {idx}"


@dataclass(frozen=True)
class Floor:
    index: int
    name: str
    ids: tuple[int, ...]
    cut: float


@dataclass(frozen=True)
class Catalogue:
    levels: tuple[Floor, ...]
    bottom: float
    top: float
    shared_height: bool


def catalogue(model, low, high):
    """Group only declared labels. Order them by elevation, not source ID.

    A camera frames members of a group. The cut itself applies to the entire
    plant by base height, so unlabelled and cross-storey objects stay eligible.
    Floor tags are descriptive, not visibility masks or inspection filters.
    """
    if len(model.floor) == 0:
        return Catalogue((), 0., 0., False)
    z = np.asarray(low)[:, 2]
    top = float(np.asarray(high)[:, 2].max())
    bottom = float(z.min())
    groups = {}
    for i, tag in enumerate(model.floor):
        if tag >= 0:
            groups.setdefault(tag, []).append(i)

    # The median is less sensitive than the minimum to a single riser or a
    # moved member below the storey. A roof provides the last upper boundary.
    elevations = {}
    for tag, ids in groups.items():
        center = float(np.median(z[ids]))
        elevations.setdefault(center, []).append(tag)
    heights = sorted(elevations)
    roof = model.meta.get("floors")
    levels = []
    for k, height in enumerate(heights):
        # A cut hides a base exactly on the plane. For a thin object far from
        # the origin even the box top or a midpoint can round back to its base.
        cut = max(top, nextafter(height, inf))
        if k + 1 < len(heights):
            above = heights[k + 1]
            edge = min(float(z[groups[tag]].min()) for tag in elevations[above])
            # PlantView hides whole objects starting at or above the cut.
            # If the higher group reaches down into this one, do not let an
            # outlier hide the selected storey.
            cut = edge if edge > height else max(nextafter(height, above), height + (above - height) * .5)
        for tag in sorted(elevations[height]):
            if tag != roof:
                levels.append(Floor(tag, floor_label(model, tag), tuple(groups[tag]), cut))
    return Catalogue(tuple(levels), bottom, top, len(heights) < len(groups))


def manual_height(text, floors):
    """Keep the camera out of an empty view, including on negative-Z plants."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if floors.bottom < value <= floors.top else None


def slider_height(percent, floors):
    """A normalized slider reaches a valid height even for a one-ulp range."""
    z = floors.bottom + (floors.top - floors.bottom) * (percent * .01)
    return min(floors.top, max(nextafter(floors.bottom, floors.top), z))
