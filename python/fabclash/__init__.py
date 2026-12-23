"""fabclash: exact collision / clearance checking for mesh-based factory digital twins.

The heavy lifting is in the C++ extension ``_fabclash`` (built by ``build.bat``);
this package re-exports it and adds the pure-Python tooling around it.
"""
from ._fabclash import *  # noqa: F401,F403
from . import _fabclash as native  # noqa: F401

from .editor import Editor
from .grid_import import load_editor

STATUS_NAMES = {0: "clear", 1: "clearance", 2: "contact", 3: "hard", 4: "contained", 5: "unknown"}


def clash_table(scene, names=None):
    """The scene's current violations as a list of dicts, worst first (hard, contained,
    unknown, contact, clearance by increasing distance).  ``names`` optionally maps an
    instance id to a label."""
    c = scene.clashes()
    rank = {3: 0, 4: 1, 5: 2, 2: 3, 1: 4}
    rows = []
    for i in range(len(c["a"])):
        a, b, st = int(c["a"][i]), int(c["b"][i]), int(c["status"][i])
        rows.append(dict(a=a, b=b, status=STATUS_NAMES[st], distance=float(c["distance"][i]), required=float(c["required"][i]),
                         exact=bool(c["exact"][i]), point_a=c["pa"][i].tolist(), point_b=c["pb"][i].tolist(),
                         name_a=None if names is None else names[a], name_b=None if names is None else names[b], _rank=rank[st]))
    rows.sort(key=lambda r: (r["_rank"], r["distance"], r["a"], r["b"]))
    for r in rows:
        del r["_rank"]
    return rows
