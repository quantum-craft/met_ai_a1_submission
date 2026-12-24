"""Read-only M7 design probes. Run with the submission's Python 3.12, -B.
No Kit window, renderer, GUI gestures, saved stages or application edits.
The only output is JSON on stdout.
"""
from pathlib import Path
import ast
import json
import os
import sys
from collections import Counter

import numpy as np

app = Path(__file__).resolve().parents[2]
interview = app / "examples" / "interview"
sys.path[:0] = [str(app / "python"), str(interview)]
import catalog
import controller
import inspection
import presentation
import fabclash as fc
from fabclash import fab

usd = next(Path(r"C:\isaacsim\extscache").glob("omni.usd.libs-*/"))
dll = os.add_dll_directory(str(usd / "bin"))
sys.path.insert(0, str(usd))
os.environ["PXR_PLUGINPATH_NAME"] = str(usd / "usd")
from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf, Vt


def view_types():
    # Use the existing PlantView methods without importing the Kit UI classes.
    src = interview / "usd_view.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    tree.body = tree.body[:next(i for i, n in enumerate(tree.body)
                                if isinstance(n, ast.ClassDef) and n.name == "Overlay")]
    tree.body = [n for n in tree.body if not isinstance(n, ast.Import)
                 or not n.names[0].name.startswith("omni.")]
    ns = {"__name__": "plant_view_study"}
    exec(compile(tree, str(src), "exec"), ns)
    return ns["PlantView"], ns["CLASS_COLOR"]


def scope_evidence(q):
    report = {}
    current = {}
    multi = None
    zone = None
    for scope in ("all", "equipment_structure"):
        rows = q.scan(scope)["rows"]
        checks = []
        for pos, row in enumerate(rows, 1):
            poses, item = inspection.selected(q.snapshot, row)
            pair = (item["a"], item["b"])
            n = len(item.get("regions", []))
            show = bool(item.get("intersection_mesh") and item["complete"] and n > 1)
            evidence = (item["complete"], item["regions"], item["overlap_m3"], show)
            if scope == "all":
                current[pair] = evidence
                if show and multi is None:
                    multi = (poses, item)
                if item["quantity"] == "reserved_space" and zone is None:
                    zone = (poses, item)
            else:
                assert current[pair] == evidence
            checks.append(dict(pos=pos, ids=pair, regions=n, show_region_controls=show,
                               volumes_l=[round(x["overlap_m3"] * 1000, 3) for x in item["regions"]]))
        report[scope] = dict(pairs=checks, filters={
            f: [i + 1 for i in presentation.visible_rows(rows, f)] for f in presentation.FILTERS})
    assert multi and zone
    return report, multi, zone


def ghost_evidence(view, colors, demo, multi, zone):
    stage = view.stage
    session = stage.GetSessionLayer()
    instancer = view._instancer
    def shader(name):
        return UsdShade.Shader.Get(stage, "/World/Looks/" + name + "/Shader")

    def opacity(name):
        return shader(name).GetInput("opacity").Get()

    def signature():
        return (len(list(stage.Traverse())), tuple(instancer.GetInvisibleIdsAttr().Get()),
                tuple(instancer.GetPrototypesRel().GetTargets()), tuple(instancer.GetIdsAttr().Get()),
                tuple(instancer.GetProtoIndicesAttr().Get()), np.asarray(instancer.GetPositionsAttr().Get()).tobytes(),
                tuple(opacity(s) for s in ("pair_a", "pair_b", "intersection")), demo.revision)

    view.inspection(*multi)
    assert set(multi[0]).issubset(set(instancer.GetInvisibleIdsAttr().Get()))
    initial = signature()
    original = [(opacity(k), shader(k).GetInput("diffuseColor").Get()) for k in colors]
    initial_layers = list(session.subLayerPaths)
    # Use a private anonymous layer. Never clear or replace the camera/session layer.
    for alpha in (.04, .08, .12):
        layer = Sdf.Layer.CreateAnonymous("m7_fade.usda")
        session.subLayerPaths.insert(0, layer.identifier)
        try:
            with Usd.EditContext(stage, layer):
                for name in colors:
                    shader(name).CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(alpha)
                    shader(name).GetInput("diffuseColor").Set(Gf.Vec3f(.32, .35, .38))
            assert all(abs(opacity(k) - alpha) < 1e-6 for k in colors)
            assert signature() == initial
            assert stage.GetPrimAtPath("/World/Inspection/Intersection")
        finally:
            session.subLayerPaths.remove(layer.identifier)
        assert signature() == initial and list(session.subLayerPaths) == initial_layers
        assert original == [(opacity(k), shader(k).GetInput("diffuseColor").Get()) for k in colors]
    # Demonstrate the access outline exception and a dedicated overlay binding.
    view.inspection(*zone)
    # The active intersection also has an Outline. Probe only the selected pair.
    outlines = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/pair"))
                if p.GetName() == "Outline"]
    assert outlines
    api = UsdShade.MaterialBindingAPI(outlines[0])
    binding = str(api.ComputeBoundMaterial()[0].GetPath())
    dedicated = view._material("FocusOutline", colors["access"])
    api.Bind(dedicated)
    assert str(api.ComputeBoundMaterial()[0].GetPath()) != binding
    view.clear_inspection()
    return dict(usd_version=Usd.GetVersion(), instances=len(initial[3]), prototypes=len(initial[2]),
                background_shaders=len(colors), pair_opacity=initial[6][:2],
                tested_opacity=[.04,.08,.12], roundtrips=3,
                original_zone_outline_binding=binding, separate_binding_probed=True,
                positions_ids_and_pair_preserved=True, rendered=False)


def focus_evidence(view, model):
    # Fit a portrait viewport. Centre-ray intersections are a proxy only.
    # Compare the existing eight azimuths with an object-relative roof cut.
    def first_hit(eye, target):
        direction = target - eye
        u, w = (view._box_lo-eye)/direction, (view._box_hi-eye)/direction
        near, far = np.minimum(u,w).max(axis=1), np.maximum(u,w).min(axis=1)
        hit = (near <= far) & (far >= 0) & (near <= 1)
        hit[list(view._hidden)] = False
        times = {}
        for j in np.flatnonzero(hit):
            points, faces = model.geometry[model.mesh_names[model.mesh[j]]]
            pose = model.xf[j]  # fresh revision zero
            ps = points @ pose[:3,:3].T + pose[:3,3]
            a,b,c = ps[np.asarray(faces).reshape(-1,3)].transpose(1,0,2)
            p, q = b-a, c-a
            h = np.cross(direction, q)
            det = (p*h).sum(axis=1)
            keep = abs(det) > 1e-10
            diff = eye - a[keep]
            r = np.cross(diff,p[keep])
            x = (diff*h[keep]).sum(axis=1)/det[keep]
            y = r @ direction/det[keep]
            t = (r*q[keep]).sum(axis=1)/det[keep]
            valid = (x >= -1e-10) & (y >= -1e-10) & (x+y <= 1+1e-10) & (t>0) & (t<=1)
            if np.any(valid):
                times[j] = min(t[valid])
        return min(times,key=times.get) if times else None

    ids = [i for i,c in enumerate(model.cls) if c == fab.PRECISION]
    result = []
    base = view._hidden.copy()
    try:
        for ratio in (1., 1.5):
            for cut in (False, True):
                hits = Counter()
                for i in ids:
                    view._hidden = base.copy()
                    if cut:
                        view._hidden.update(np.flatnonzero(view._low_z > view._box_hi[i,2]).tolist())
                    eye,target = view.frame(i, aspect=.64, fov_ratio=ratio, avoid_blockers=True)
                    first = first_hit(eye,target)
                    hits["target" if first==i else model.tag[first] if first is not None else "miss"] += 1
                result.append(dict(aperture_over_focal=ratio, cut_above_object=cut, hits=hits))
    finally:
        view._hidden = base
    return result


def measure_evidence(q, m, external=False):
    ids = [i for i, c in enumerate(m.cls) if c == fab.PRECISION]
    # External fixture: the user can choose the structure role + its post asset.
    pillars = [i for i,c in enumerate(m.cls) if c == fab.STRUCT and
               (m.mesh_names[m.mesh[i]] == "post" if external else m.tag[i] == "column")]
    result = fc.measure_columns(q.snapshot, 3., instruments=ids, columns=pillars)
    summary = Counter()
    for r in result["rows"]:
        t = q.measure_pair(r["a"],r["b"]) if r["reason"] == "overlap_measure_pending" else r
        if not t["complete"] or r["radius_boundary"]:
            summary["review"] += 1
        elif t.get("overlap_m3"):
            summary["overlap"] += 1
        else:
            summary[t["verdict"]] += 1
    coverage = len({r["a"] for r in result["rows"]})
    out = {k:result[k] for k in ("instruments","columns","possible_pairs","candidates","cross_floor")}
    out.update(rows=len(result["rows"]), covered=coverage, after_refinement=summary)
    if external:
        default = fc.measure_columns(q.snapshot, 3.)
        out["fixture_default"] = dict(columns=default["columns"], complete=default["complete"])
    assert coverage == len(ids) and not summary["review"] and not result["asset_issues"]
    return out


def main():
    demo = controller.Demo(keep_geometry=True)
    sc = demo.open("injected")
    q = inspection.Inspector(demo)
    report, multi, zone = scope_evidence(q)
    view_cls, colors = view_types()
    view = view_cls(Usd.Stage.CreateInMemory())
    view.load(sc)
    out = dict(region=report, ghost=ghost_evidence(view, colors, demo, multi, zone),
               focus=focus_evidence(view, sc.model), injected=measure_evidence(q,sc.model))
    sc = demo.open_plant(app / "docs" / "m7-551700" / "plant.json")
    q = inspection.Inspector(demo)
    out["external"] = measure_evidence(q,sc.model,True)
    rows = q.scan()["rows"]
    ordered = presentation.visible_rows(rows, "All")
    assert len(ordered) == 1000
    for i in (20,820):
        p, r = divmod(i, catalog.RESULTS_PER_PAGE)
        assert r == 0
        assert catalog.page(ordered,p,catalog.RESULTS_PER_PAGE).items[-1] == ordered[i-1]
        assert catalog.page(ordered,p+1,catalog.RESULTS_PER_PAGE).items[0] == ordered[i]
    out["external"]["page_boundaries_checked"] = [[20,21],[820,821]]
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
