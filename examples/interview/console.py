"""Window scenarios plus standalone snapshot, audit, path and layout reports.

    .venv\\Scripts\\python.exe examples\\interview\\console.py            all scenes
    .venv\\Scripts\\python.exe examples\\interview\\console.py move rule  only these

Run 'precision' without creating a plant. Append '--json' to any one
of the report commands to export the actual records to stdout.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import fabclash as fc  # noqa: E402
from fabclash import fab, shapes  # noqa: E402

import controller as ctl  # noqa: E402


def title(text):
    print(f"\n=== {text}")


def show(label, reply):
    print(f"  {label:<28} {ctl.describe(reply)}")


def _gap(row):
    if row["status"] == "unknown" or row["distance"] is None:
        return "review"
    if row["status"] in ("hard", "contained"):
        return "overlap"
    prefix = "" if row["exact"] else "<= "
    return f"{prefix}{row['distance'] * 1000:.3f} mm"


def plant(demo):
    title("1. Whole plant")
    demo.open("clean")
    demo.check_plant()  # the first call in a process is slower; time the second
    c = demo.check_plant()
    print(f"  {c.objects:,} objects, {c.triangles:,} triangles")
    print(f"  {c.possible_pairs:,} possible pairs -> {c.candidates:,} reach the exact mesh query")
    print(f"  full check {c.ms:.1f} ms, {len(c.rows)} violations   (synthetic plant, illustrative rule distances)")

    title("2. The same plant with 11 design errors")
    sc = demo.open("injected")
    c = demo.check_plant()
    found = sorted((r["a"], r["b"], r["status"]) for r in c.rows)
    planted = sorted((e["a"], e["b"], e["status"].lower()) for e in sc.expected)
    print(f"  full check {c.ms:.1f} ms, {len(c.rows)} violations; identical to the planted list: {found == planted}")
    why = {(e["a"], e["b"]): e["why"] for e in sc.expected}
    for r in c.rows:
        print(f"    {r['status']:<10} #{r['a']:<6}{r['name_a']:<13} #{r['b']:<6}{r['name_b']:<24}"
              f" {_gap(r):>12} / {r['required'] * 1000:6.0f} mm   {why.get((r['a'], r['b']), 'unexpected pair')}")


def move(demo):
    title("3. Move machine #%d with its work area and 14 lines, +1000 mm" % ctl.MACHINE)
    sc = demo.open("move")
    print(f"  {len(sc.subject)} objects move together")
    print(f"  end pose only, on a copy:    {len(demo.end_pose_only(1000))} violations  -> a check of the last frame would approve")
    show("preview 1000 mm (whole path)", demo.preview(1000))
    for mm in (190, 210, 215):
        rows = demo.end_pose_only(mm)
        print(f"    what stands at {mm} mm:      {rows[0]['status']}, {_gap(rows[0])} ({len(rows)} pairs)")
    show("commit 1000 mm", demo.commit(1000))
    print(f"  subject still at {demo.committed_offset_mm():.3f} mm, revision {demo.revision}")
    preview = demo.preview(50)
    show("preview 50 mm", preview)
    show("commit 50 mm", demo.commit(50, revision=preview.revision, epoch=preview.epoch))
    show("the same command again", demo.commit(50, revision=preview.revision, epoch=preview.epoch))
    print(f"  subject at {demo.committed_offset_mm():.3f} mm, revision {demo.revision}")


def rule(demo):
    title("4. A requirement changes: pipe to structure 25 mm -> 40 mm")
    demo.open("move")  # a fresh scenario: home pose, 25 mm rule, revision 0
    before = demo.preview(180)
    show("preview 180 mm, 25 mm rule", before)
    show("set rule to 40 mm", demo.set_rule(fab.STRUCT, fab.PIPE, 40))
    show("commit previewed command", demo.commit(180, revision=before.revision, epoch=before.epoch))
    show("preview 180 mm, 40 mm rule", demo.preview(180))
    print(f"  subject at {demo.committed_offset_mm():.3f} mm, revision {demo.revision}")


def instrument(demo):
    title("5. A foreign pipe moved towards precision instrument #%d (own clearance 1000 mm)" % ctl.INSTRUMENT)
    sc = demo.open("instrument")
    pipe = sc.subject[0]
    named = sc.model.intended_contacts()
    own = [b for a, b in named if a == ctl.INSTRUMENT and sc.model.tag[b] == "hookup"]
    print(f"  the instrument's own lines {own} are declared contacts; pipe #{pipe} is not")
    plain = sc.model.build()
    plain.check_all()
    plain.move(np.array([pipe], dtype=np.uint32), demo.targets(900)[pipe][None])
    plain.check_all()
    print(f"  end pose 300 mm from it, class rules only:        {plain.num_clashes} violations")
    rows = demo.end_pose_only(900)
    print(f"  end pose 300 mm from it, own clearance protected: {len(rows)} violation,"
          f" {_gap(rows[0])} / {rows[0]['required'] * 1000:.0f} mm")
    show("preview 900 mm towards it", demo.preview(900))
    show("commit", demo.commit(900))


def review(demo):
    title("6. A path the engine cannot certify")
    demo.open("review")
    print("  two boxes that may touch, face to face; one is pushed 200 mm into the other")
    show("preview", demo.preview(200))
    show("commit", demo.commit(200))
    print(f"  revision {demo.revision}: nothing was released")


def gpu(demo):
    title("7. CUDA filter on the plant with the planted errors")
    demo.open("injected")
    c = demo.compare_cuda()
    if not c.available:
        print(f"  CUDA unavailable ({c.reason}). CPU checks remain available. See README.md for build options.")
        return
    print(f"  CPU only           median {c.cpu_ms:6.2f} ms")
    print(f"  CPU + CUDA filter  median {c.cuda_ms:6.2f} ms   (same {c.violations} violations in all {2 * c.rounds} runs)")
    print(f"  of {c.candidates:,} candidate pairs the GPU proved {c.proved_clear:,} far enough;"
          f" {c.sent_back:,} went back to the CPU in double precision")


def precision_report():
    rows = []
    for um in (24999, 25000, 25001):
        s = fc.Scene()
        for rule in fab.default_rules():
            s.set_rule(*rule)
        s.add_instance(s.add_mesh(fc.Mesh(*shapes.box((1, 1, 3)))), shapes.xform(), fab.STRUCT)
        pose = shapes.xform((1 + um / 1e6, 0, 0))
        s.add_instance(s.add_mesh(fc.Mesh(*shapes.box())), pose, fab.PRECISION, .025)
        sn = fc.measurement_snapshot(s, scene_id=f"column_{um}um")
        start = time.perf_counter_ns()
        r = fc.measure_clearance(sn, 0, 1, abs_tol_m=1e-9)
        r.update(query_us=(time.perf_counter_ns()-start) / 1000,
                 name_a="column", name_b="precision", input_um=um)
        if (not r["complete"] or not r["lower_m"] <= um / 1e6 <= r["upper_m"]
                or r["verdict"] != ("BLOCKED" if um < 25000 else "CLEAR")):
            raise RuntimeError(f"column measurement disagrees with analytical gap: {r}")
        rows.append(r)
    return dict(scope="precision", rows=rows, complete=True)


def factory_report(name):
    model = fab.make_fab(**fab.SIZES["L"])
    if name == "columns":
        parts = {model.mesh[i] for i, c in enumerate(model.cls) if c == fab.PRECISION}
        sn = fc.measurement_snapshot(model.build(), model=model, scene_id="clean",
                                     assembly_meshes=parts, strict=False)
        return fc.measure_columns(sn, 3.)
    if name != "clean_details":
        fab.inject_violations(model)
    sn = fc.measurement_snapshot(model.build(), model=model, strict=False,
                                 scene_id="clean" if name == "clean_details" else "injected",
                                 assembly_meshes=range(len(model.meshes)))
    if name in ("audit", "audit_all"):
        return fc.audit_volumes(sn, scope="all" if name == "audit_all" else "equipment_structure")
    return fc.plant_details(sn, scope="equipment_structure" if name == "structure" else "all")


def _print_detail(r):
    print(f"  #{r['a']} {r['name_a']} / #{r['b']} {r['name_b']}  "
          f"{r['status'] or 'unlisted'}  {r['geometry']}  {r['verdict']}")
    if r["overlap_m3"]:
        print(f"    {r['quantity']} {r['overlap_m3'] * 1000:.6f} L, {len(r['regions'])} region(s)")
        for p in r["regions"]:
            print(f"      {p['overlap_m3'] * 1000:.6f} L at {p['point_m']} m, size {p['region_size_m']} m")
    elif r["shortfall_m"] is not None:
        print(f"    gap {r['surface_gap_m'] * 1000:.3f} / {r['required_m'] * 1000:.3f} mm, "
              f"shortfall {r['shortfall_m'] * 1000:.3f} mm")
        print(f"    world m: {r['pa_m']} -> {r['pb_m']}")
    if r.get("volume_upper_m3"):
        print(f"    volume unresolved below {r['volume_upper_m3']:.4g} m^3 (outward box bound)")
    if not r["complete"]:
        print(f"    REVIEW {r['reason']}")


def report(name, as_json):
    if name in ("drag", "layout", "layout_commit"):
        import proposals
        data = {"drag": proposals.drag_report, "layout": proposals.layout_report,
                "layout_commit": proposals.layout_commit_report}[name]()
        if not as_json:
            proposals.print_report(data)
            return
    else:
        data = precision_report() if name == "precision" else factory_report(name)
    if as_json:
        print(json.dumps(data, allow_nan=False, ensure_ascii=True))
        return
    title(data["scope"])
    if name == "precision":
        for r in data["rows"]:
            print(f"  #0 column / #1 precision  {r['policy']}  {r['verdict']}"
                  f"  {r['surface_gap_m'] * 1000:.3f} mm / {r['required_m'] * 1000:.3f} mm"
                  f"  margin {r['margin_m'] * 1e6:+.3f} um  {r['query_us']:.1f} us")
            print(f"    world m: {r['pa_m']} -> {r['pb_m']}"
                  f"  gap [{r['lower_m']:.15g}, {r['upper_m']:.15g}] m")
    else:
        print(f"  {data['possible_pairs']:,} possible pairs -> {data['candidates']:,} candidates"
              f" -> rows={len(data['rows'])}, complete={data['complete']}")
        if name == "columns":
            print(f"  3 m surface radius, {data['cross_floor']} cross-floor pairs")
        else:
            print(f"  {data['coverage']}, {data['positive_count']} positive volumes, "
                  f"{data['bounded_volume_count']} sub-resolution bounds")
            for r in data["rows"][:20]:
                _print_detail(r)
            if len(data["rows"]) > 20:
                print("  First 20 rows shown. Append --json to export all rows.")
        if not data["complete"]:
            print(f"  REVIEW: {len(data['asset_issues'])} unresolved assets,"
                  f" {data['pending_count']} pairs pending")


SCENES = {"plant": plant, "move": move, "rule": rule, "instrument": instrument, "review": review, "gpu": gpu}
REPORTS = ("precision", "columns", "structure", "details", "clean_details",
           "audit", "audit_all", "drag", "layout", "layout_commit")

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(SCENES)
    as_json = "--json" in wanted
    if as_json:
        wanted.remove("--json")
        if len(wanted) != 1 or wanted[0] not in REPORTS:
            sys.exit("--json expects one of: " + ", ".join(REPORTS))
    unknown = [w for w in wanted if w not in SCENES and w not in REPORTS]
    if unknown:
        sys.exit(f"unknown scene {unknown}; choose from {[*SCENES, *REPORTS]}")
    demo = None
    for w in wanted:
        if w in REPORTS:
            report(w, as_json)
            continue
        if demo is None:
            t0 = time.perf_counter()
            demo = ctl.Demo("L")
            print(f"plant 'L' generated in {time.perf_counter() - t0:.2f} s")
        SCENES[w](demo)
