"""Export the standalone interaction study to build/, preserving the original in docs/."""
import sys, json
from pathlib import Path
import numpy as np

study = Path(__file__).resolve().parent
app = study.parents[1]
sys.path[:0] = [str(app / "python"), str(app / "examples/interview")]
import controller, inspection, presentation
from fabclash import fab

def mesh(v,f):
    return [np.round(np.asarray(v),6).ravel().tolist(), np.asarray(f).ravel().tolist()]

demo=controller.Demo(keep_geometry=True)
sc=demo.open("injected")
q=inspection.Inspector(demo)
m=sc.model
lo,hi=np.array([m.world_box(i) for i in range(len(m))]).transpose(1,0,2)
roles=np.array(m.cls)
rows=q.scan()["rows"]
records=[]
for row in rows:
    poses,t=inspection.selected(q.snapshot,row)
    models=[]
    for i,pose in poses.items():
        v,f=m.meshes[m.mesh[i]].geometry()
        models.append(mesh(v @ pose[:3,:3].T + pose[:3,3],f))
    rg=t.get("regions",[])
    points=[r["point_m"] for r in rg] or [t[k] for k in ("pa_m","pb_m") if t.get(k) is not None]
    if t.get("intersection_mesh"):
        geo=t["intersection_mesh"]
        models.append(mesh(geo["vertices_m"],geo["triangles"]))
    ids=list(poses)
    ctr=(np.min(lo[ids],axis=0)+np.max(hi[ids],axis=0))*.5
    reach=np.linalg.norm(hi[ids].max(axis=0)-lo[ids].min(axis=0))
    delta=np.maximum(0.,np.maximum(lo-ctr,ctr-hi))
    near=np.linalg.norm(delta,axis=1)
    order=[int(i) for i in np.argsort(near) if i not in ids and roles[i]!=fab.ACCESS and near[i]<max(7.,reach*1.3) and lo[i,2]<max(hi[ids,2])+.25 and hi[i,2]>min(lo[ids,2])-.8]
    around=np.round(np.stack((lo[order[:36]],hi[order[:36]]),axis=1),4).tolist()
    records.append(dict(ids=ids, names=[t['name_a'],t['name_b']],models=models,around=around,
                       points=points,regions=[r["overlap_m3"]*1000 for r in rg],
                       liters=t["overlap_m3"]*1000 if t["overlap_m3"] else None,
                       zone=t["quantity"]=="reserved_space",upper=bool(t.get("volume_issue")),
                       gap=(t.get("surface_gap_m") or 0.)*1000, required=(t.get("required_m") or 0.)*1000,
                       short=(t.get("shortfall_m") or 0.)*1000))
scoped={(r['a'],r['b']) for r in q.scan("equipment_structure")["rows"]}
data=dict(rows=records,groups={f:presentation.visible_rows(rows,f) for f in presentation.FILTERS},
          building=[i for i,x in enumerate(records) if tuple(x["ids"]) in scoped])
source=(study/"prototype.template.html").read_text(encoding='utf-8')
payload=json.dumps(data,ensure_ascii=True,separators=(",",":")).replace("<",r"\u003c")
output = app / "build" / "M7_配對導覽原型.html"
output.parent.mkdir(exist_ok=True)
output.write_text(source.replace("/*DATA*/",payload),encoding="utf-8")
