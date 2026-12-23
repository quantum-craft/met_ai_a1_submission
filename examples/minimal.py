"""The smallest complete use of the engine: two assets, three objects, two rules.

    python examples/minimal.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import fabclash as fc  # noqa: E402
from fabclash import shapes  # noqa: E402

TOOL, FLOOR = 0, 1

scene = fc.Scene()
tool = scene.add_mesh(fc.Mesh(*shapes.box((2.0, 1.0, 1.5))))  # vertices (n, 3) in metres, triangles (m, 3)
slab = scene.add_mesh(fc.Mesh(*shapes.box((20.0, 10.0, 0.5))))

scene.set_rule(TOOL, TOOL, clearance=0.6, policy=fc.Policy.CHECK)  # tools keep 0.6 m apart
scene.set_rule(TOOL, FLOOR, policy=fc.Policy.ALLOW_CONTACT)        # a tool may stand on the floor, not sink into it

floor = scene.add_instance(slab, shapes.xform((0, 0, -0.25)), cls=FLOOR)
a = scene.add_instance(tool, shapes.xform((-2.0, 0, 0.75)), cls=TOOL)
b = scene.add_instance(tool, shapes.xform((+2.0, 0, 0.75)), cls=TOOL)


NAMES = {floor: "floor", a: "tool A", b: "tool B"}


def show(what):
    rows = fc.clash_table(scene, names=NAMES)
    print(f"{what}: {len(rows)} violation(s)")
    for r in rows:
        gap = "overlap" if r["status"] in ("hard", "contained") else "review"
        if r["status"] in ("contact", "clearance") and r["distance"] is not None:
            gap = f"{'' if r['exact'] else '<= '}{r['distance'] * 1e3:.1f} mm apart"
        print(f"    {r['status']:9s} {r['name_a']} / {r['name_b']}: {gap}, {r['required'] * 1e3:.0f} mm required")


scene.check_all()  # the plant-wide check
show("as designed (2.0 m apart)")

ids = np.array([b], dtype=np.uint32)
for x, what in ((0.5, "B dragged to 0.5 m from A"), (-0.2, "B dragged into A"), (0.6, "B exactly at the limit"), (2.0, "B back in place")):
    # A's near face is at x = -1 and B is 2 m long, so B centred at x leaves a gap of x.
    scene.move(ids, shapes.xform((x, 0, 0.75))[None])  # incremental: only B's neighbourhood is re-examined
    show(what)

# objects can be added and removed while editing; both are incremental as well
c = scene.insert(tool, shapes.xform((0, 0, 0.75), (0, 0, np.pi / 2)), cls=TOOL)  # turned 90 degrees, 0.5 m from A and from B
NAMES[c] = "tool C"
show("a third tool inserted between A and B")
scene.remove_instance(c)
show("and removed again")

scene.move(ids, shapes.xform((2.0, 0, 0.70))[None])
show("B sunk 50 mm into the floor")
