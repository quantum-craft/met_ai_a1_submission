"""Presentation of measured rows, independent of USD and its float precision."""
import math
import numpy as np
from fabclash.fab import CLASS_NAMES

CYAN = 0xFFF2CE62
MUTED = 0xFFB6A797
WHITE = 0xFFF8F3EF
GOLD = 0xFF68C8FF
GREEN = 0xFFA3E27C
RED = 0xFF817AFF
PURPLE = 0xFFEF9BCF


def xyz(p):
    return " / ".join(f"{v:.6f}" for v in p) if p is not None else "unavailable"


def volume(v):
    if v is None:
        return "unresolved"
    if v >= .001:
        return f"{v*1000:,.3f} L"
    if v >= 1e-9:
        return f"{v*1e6:.3f} cm3"
    return f"{v:.4g} m3"


def row_key(r):
    return tuple(r.get(k) for k in ("scene_id", "epoch", "revision", "pose_kind", "target_id", "t", "a", "b"))


FILTERS = ("All", "Material", "Zone", "Short", "Touch", "Review")


def visible_rows(rows, category):
    """Keep source indices. A contact may also have a shortfall or an unresolved thin layer."""
    if category not in FILTERS:
        raise ValueError("unknown list filter")
    if category == "All":
        return list(range(len(rows)))
    if category == "Review":
        return [i for i, r in enumerate(rows) if not r.get("complete") or r.get("volume_issue")]
    if category == "Touch":
        return [i for i, r in enumerate(rows) if r.get("geometry") == "contact" or r.get("status") == "contact"]
    key = "shortfall_m" if category == "Short" else "overlap_m3"
    indices = [i for i, r in enumerate(rows) if r.get("complete") and (r.get(key) or 0) > 0
               and (category == "Short" or (r["quantity"] == "reserved_space") == (category == "Zone"))]
    return sorted(indices, key=lambda i: rows[i][key], reverse=True)


def identity(r):
    return f"#{r['a']} {r['name_a'] or 'A'}  /  #{r['b']} {r['name_b'] or 'B'}"


def metric(r):
    if not r.get("complete"):
        return "Review" if "complete" in r else "Pending"
    if r.get("overlap_m3"):
        return volume(r["overlap_m3"])
    if r.get("shortfall_m"):
        return f"Short {r['shortfall_m']*1000:.3f} mm"
    if r.get("surface_gap_m") is not None:
        return f"Gap {r['surface_gap_m']*1000:.3f} mm"
    return "Unavailable"


def row_text(r):
    floor = [r.get("floor_a"), r.get("floor_b")]
    floors = " / ".join("-" if x is None else str(x) for x in floor)
    status = r.get("status") or r.get("geometry") or "pending"
    kind = "zone" if r.get("quantity") == "reserved_space" else status
    return f"{identity(r)}\n{kind.upper()}    {metric(r)}    |    levels {floors}"


def detail_text(r, index=0):
    """One row drives both the panel and the marker. No fallback box centres."""
    source = f"{r['scene_id']}  /  {r['pose_kind']}  /  rev {r['revision']}"
    if r.get("target_id"):
        source += f"  /  {r['target_id']}"
    tag = r.get("status") or r.get("geometry")
    roles = " / ".join(CLASS_NAMES[i] if 0 <= i < len(CLASS_NAMES) else f"class {i}"
                       for i in (r["class_a"], r["class_b"]))
    text = [identity(r), f"{roles}    |    {tag}   |   {r['policy']}   |   {r['verdict']}"]
    if not r.get("complete"):
        text.append("Review  /  " + str(r.get("reason") or "no verified measurement"))
    elif r.get("regions"):
        regions = r["regions"]
        part = regions[index]
        kind = "Reserved space" if r["quantity"] == "reserved_space" else "Material"
        text += [f"{kind} overlap    {volume(r['overlap_m3'])} total",
                 f"Region {index+1} of {len(regions)}    {volume(part['overlap_m3'])}",
                 f"Interior XYZ (m)    {xyz(part['point_m'])}",
                 f"Region size (m)    {xyz(part['region_size_m'])}"]
        if r["contains"]:
            text.append("Containment    " + r["contains"])
    elif r.get("surface_gap_m") is not None:
        d, req = r["surface_gap_m"], r["required_m"]
        note = f"{d*1000:.3f} mm"
        if req is not None:
            note += f", required {req*1000:g} mm"
        text.append("Gap    " + note)
        if r["margin_m"] is not None:
            text.append(f"Margin {r['margin_m']*1e6:+.3f} um    |    Short {r['shortfall_m']*1000:.3f} mm")
        if r.get("design_m") is not None:
            text.append(f"Design {r['design_m']*1000:g} mm    |    Effective {req*1000:g} mm")
        if r.get("lower_m") is not None:
            text.append(f"Bounds (mm)   {r['lower_m']*1000:.11f} .. {r['upper_m']*1000:.11f}")
        if r.get("volume_upper_m3"):
            text.append(f"Thin overlap unresolved   <= {r['volume_upper_m3']:.3g} m3")
        text += ["A (m)    " + xyz(r["pa_m"]), "B (m)    " + xyz(r["pb_m"])]
    text += [source, f"{r['volume_method'] or r['method']}  /  {r['quality']}"]
    return "\n".join(text)


def camera_for(r, *, close=False, region=0):
    """Focus either the evidence bounds or the actual measured segment."""
    if not r.get("complete"):
        return None
    if r.get("regions"):
        item = r["regions"][region] if close else r
        lo, hi = np.asarray(item["region_box_m"])
        aim, span = (lo + hi) / 2, np.linalg.norm(hi-lo)
        direction = np.array([-.52, -.76, .46])
        if r["name_a"] == "slab" or r["name_b"] == "slab":
            direction = np.array([-.33, -.42, .91])
        back = max(.18, 1.65 * span)
    elif r.get("pa_m") is not None and r.get("pb_m") is not None:
        p, q = np.asarray(r["pa_m"]), np.asarray(r["pb_m"])
        aim = (p + q) * .5
        span = math.dist(p, q)
        # Keep both ends visible. A view parallel to a short gap hides its length.
        direction = np.array([.33, -1., .32])
        if span > 0 and abs(direction @ (p-q)) > .8 * span:
            direction = np.array([-1., -.25, .32])
        back = max(.15 if close else 2.7, span * (3.5 if close else 1.65))
    else:
        return None
    return aim + back * direction, aim
