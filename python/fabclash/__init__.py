"""fabclash: exact collision / clearance checking for mesh-based factory digital twins.

The heavy lifting is in the C++ extension ``_fabclash`` (built by ``build.bat``);
this package re-exports it and adds the pure-Python tooling around it.
"""
import math as _math

from ._fabclash import *  # noqa: F401,F403
from . import _fabclash as native  # noqa: F401

from .editor import Editor
from .grid_import import load_editor

STATUS_NAMES = {0: "clear", 1: "clearance", 2: "contact", 3: "hard", 4: "contained", 5: "unknown"}


def clash_table(scene, names=None, *, clashes=None):
    """The scene's current violations as a list of dicts, worst first (hard, contained,
    unknown, contact, clearance by increasing distance).  ``names`` optionally maps an
    instance id to a label. Pass the arrays from check_roles as ``clashes`` for
    a scoped report. Without a face witness the distance and points are None.
    Provisional witnesses are upper bounds, not verified minimum gaps."""
    c = scene.clashes() if clashes is None else clashes
    rank = {3: 0, 4: 1, 5: 2, 2: 3, 1: 4}
    rows = []
    for i in range(len(c["a"])):
        a, b, st = int(c["a"][i]), int(c["b"][i]), int(c["status"][i])
        ta, tb = int(c["ta"][i]), int(c["tb"][i])
        rows.append(dict(a=a, b=b, status=STATUS_NAMES[st], distance=float(c["distance"][i]), required=float(c["required"][i]),
                         exact=bool(c["exact"][i]), point_a=c["pa"][i].tolist(), point_b=c["pb"][i].tolist(),
                         ta=ta if ta >= 0 else None, tb=tb if tb >= 0 else None,
                         name_a=None if names is None else names[a], name_b=None if names is None else names[b], _rank=rank[st]))
    rows.sort(key=lambda r: (r["_rank"], r["distance"], r["a"], r["b"]))
    for r in rows:
        del r["_rank"]
        # Sort native distances before converting the missing-witness sentinel.
        # A real contact can be at (0, 0, 0), so never infer validity from XYZ.
        if r["ta"] is None or r["tb"] is None or not _math.isfinite(r["distance"]):
            r.update(point_kind="unavailable", point_a=None, point_b=None, distance=None)
        elif not r["exact"] or r["status"] == "unknown":
            r["point_kind"] = "provisional"
        else:
            r["point_kind"] = "surface_pair"
    return rows


from .measure import MeasurementSnapshot, measurement_snapshot, measure_clearance  # noqa: E402
from .reports import measure_columns, scan_plant  # noqa: E402
from .support import bind_supports  # noqa: E402
from .detail import audit_volumes, measure_interference, plant_details  # noqa: E402
from .layout import LayoutTrial  # noqa: E402
