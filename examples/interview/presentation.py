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


def display_gap(metres, *, signed=False):
    """Keep sub-micrometre magnitudes distinct from a displayed zero."""
    if 0 < abs(metres) < 1.e-6:
        return f"{metres*1e6:+.4g} um" if signed else f"{metres*1e6:.4g} um"
    return f"{metres*1000:+.3f} mm" if signed else f"{metres*1000:.3f} mm"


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
    if r.get("volume_upper_m3") is not None:
        return "Volume bound   /   " + ("Review" if not r.get("complete") else
                                        "Gap " + display_gap(r["surface_gap_m"])
                                        if r.get("surface_gap_m") is not None else "Unresolved")
    if not r.get("complete"):
        return "Review" if "complete" in r else "Pending"
    if r.get("overlap_m3"):
        return volume(r["overlap_m3"])
    if r.get("shortfall_m"):
        return f"Short {r['shortfall_m']*1000:.3f} mm"
    if r.get("surface_gap_m") is not None:
        return f"Gap {r['surface_gap_m']*1000:.3f} mm"
    return "Unavailable"


def row_text(r, model=None):
    from floors import floor_label
    floor = [r.get("floor_a"), r.get("floor_b")]
    floors = " / ".join(floor_label(model, x) if model is not None else
                        "-" if x is None else str(x) for x in floor)
    status = r.get("status") or r.get("geometry") or "pending"
    kind = "zone" if r.get("quantity") == "reserved_space" else status
    return f"{identity(r)}\n{kind.upper()}    {metric(r)}    |    {floors}"


def _cavity_total(r):
    # The signed volume remains valid even if a cavity wall has no known owner.
    return (r.get("reason") == r.get("region_issue") == "unassigned_cavity"
            and (r.get("overlap_m3") or 0) > 0)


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
        if _cavity_total(r):
            text.append(f"Total overlap    {volume(r['overlap_m3'])}    /    Regions unavailable")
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
        if r.get("volume_upper_m3") is not None:
            text.append(f"Thin overlap unresolved   <= {r['volume_upper_m3']} m3")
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
        if hi[2] - lo[2] < .25 * span:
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


def _short_name(name, fallback):
    """The full asset tag remains in the technical detail, next to the same ID."""
    tag = name or fallback
    if tag.startswith(("tool_small_", "tool_big_")):
        return "Machine"
    if tag.startswith("precision_") or tag == "precision":
        return "Precision tool"
    return tag.replace("_", " ").capitalize()


def evidence_points(r, index=0):
    """Return only verified evidence, in A/B order for a measured gap."""
    if not r.get("complete"):
        return ()
    if r.get("regions"):
        return (r["regions"][index]["point_m"],)
    if r.get("pa_m") is None or r.get("surface_gap_m") is None:
        return ()
    if r["point_kind"] == "contact":
        return (r["pa_m"],)
    return (r["pa_m"], r["pb_m"])


def evidence_card(r, index=0):
    """Format a selected row, using its verdict, never rounded display values.

    Location holds zero, one or two world XYZ points in metres.
    Incomplete rows may retain provisional surface points. Do not show those.
    """
    a = _short_name(r.get("name_a"), "A")
    b = _short_name(r.get("name_b"), "B")
    title = identity(r) if r.get("scene_id") == "external" else f"#{r['a']} {a}  /  #{r['b']} {b}"
    card = dict(title=title,
                status=r.get("verdict", "REVIEW"), metric="Unavailable",
                metric_label="Measurement", secondary="", location=evidence_points(r, index), note="")
    upper = r.get("volume_upper_m3")
    if upper is not None:
        # Formatting with a fixed number of digits could round an upper bound down.
        issue = r.get("volume_issue") or "volume_unresolved"
        reason = ("Overlap is below the resolution of the volume calculation."
                  if issue == "subresolution_overlap" else issue.replace("_", " ").capitalize() + ".")
        card["note"] = f"{reason}\nUpper bound {upper} m3. Exact volume unknown."
    if not r.get("complete"):
        card["status"] = "REVIEW" if "complete" in r else "PENDING"
        reason = (r.get("reason") or "Awaiting measurement").replace("_", " ")
        card["secondary"] = reason[0].upper() + reason[1:]
        if (r.get("reason") == "off_surface_witness" and r.get("lower_m") is not None
                and r.get("upper_m") is not None):
            # Report an interval, not a nearest point or a measured distance.
            from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
            lo = Decimal.from_float(r["lower_m"]) * 1000
            hi = Decimal.from_float(r["upper_m"]) * 1000
            card.update(metric="Bounds only", metric_label="Surface distance",
                        note=f"{lo.quantize(Decimal('0.000001'), rounding=ROUND_FLOOR)} to "
                             f"{hi.quantize(Decimal('0.000001'), rounding=ROUND_CEILING)} mm")
        if _cavity_total(r):
            card.update(metric=volume(r["overlap_m3"]), metric_label="Total overlap",
                        secondary="Individual regions unavailable",
                        note="Could not assign a cavity to a region.")
        return card
    if card["status"] == "NOT_APPLICABLE":
        card["note"] = ("Measurement only. No applicable rule. " + card["note"]).rstrip()
    if r.get("regions"):
        regions = r["regions"]
        part = regions[index]
        kind = "reserved space" if r["quantity"] == "reserved_space" else "material"
        card.update(metric=volume(r["overlap_m3"]), metric_label=f"Total {kind} overlap",
                    secondary=f"Region {index+1} of {len(regions)}    {volume(part['overlap_m3'])}")
    elif r.get("overlap_m3"):
        card.update(metric=volume(r["overlap_m3"]), metric_label="Total overlap",
                    secondary="Individual regions unavailable", location=(),
                    note=str(r.get("region_issue") or "Region assignment unresolved").replace("_", " "))
    elif r.get("surface_gap_m") is not None:
        contact = r["point_kind"] == "contact"
        card.update(metric=display_gap(r["surface_gap_m"]),
                    metric_label="Contact gap" if contact else "Measured gap")
        required, margin = r.get("required_m"), r.get("margin_m")
        if required is not None:
            card["secondary"] = f"Required {required*1000:g} mm"
            if margin is not None:
                if abs(margin) < .001:
                    delta = f"Margin {margin*1e6:+.3f} um"
                elif margin < 0:
                    delta = f"Short {r['shortfall_m']*1000:.3f} mm"
                else:
                    delta = f"Margin {margin*1000:+.3f} mm"
                card["secondary"] += "    " + delta
        if contact and not card["note"]:
            card["note"] = "Contact allowed" if card["status"] == "CLEAR" else "Contact prohibited"
    return card
