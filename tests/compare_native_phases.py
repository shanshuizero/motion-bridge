from pathlib import Path
from collections import Counter
from rig_v2 import native_stable as stable
from rig_v2.native_plausibility import audit
from product.workflow import file_hash
import numpy as np
import csv,json,sys
base = Path(sys.argv[1])
out = Path(sys.argv[2])
summary = json.loads((out/'summary.json').read_bytes())
counts=Counter()
rows=[]
events=[Counter(),Counter(),Counter()]
for path in sorted((out/'qa').glob('*/quality.json')):
    q=json.loads(path.read_bytes())
    old=json.loads((base/'qa'/path.parent.name/'quality.json').read_bytes())
    assert old["source_sha256"]==q["source_sha256"]==file_hash(Path(q["source"]))
    assert q["reference_sha256"]==old["reference_sha256"]
    assert file_hash(Path(q["output"]))==q["output_sha256"]
    assert file_hash(Path(old["output"]))==old["output_sha256"]
    b=q["candidates"][0]["quality"]
    before=old["candidates"][0]["quality"]
    p=b.get('plausibility',{})
    if not p.get("available"):
        print("unavailable",path,p)
        continue
    src,after=p['source'],p['final']
    # The original & both outputs are measured with the same fixed phase mask.
    ref=audit(q['source'],old['output'],q['reference'],b)['final']
    for counter,x in zip(events,(src,ref,after)):
        counter.update(item['issue'] for item in x['events'])
    def slip(row):
        return max([r.get('fit_rms_mps',r['source_rms_mps']) for r in row.get('windows',[])],default=None)
    a=b["single_support"].get("plan",{})
    counts["plan"]+=bool(a)
    counts["multiple"]+=len(a.get("alternatives",[]))>1
    counts["quintic"]+=a.get("transition")=="quintic"
    counts["slip_regressed_vs_source"]+=len(stable.slip_warnings(b.get("windows",[])))
    counts["worse_vs_06"]+=bool((slip(b) or 0)>(slip(before) or 0)+1e-5)
    counts["improved_vs_06"]+=bool((slip(b) or 0)<(slip(before) or 0)-1e-5)
    counts['stages_differ']+=old["export_stage"]!=q["export_stage"]
    counts["physics_available"]+=after["physics_samples"]>0
    rows.append([q["take"],q["output"],a.get('transition',''),len(a.get('alternatives',[])),
        slip(before),slip(b),*[r[k] for k in ('physics_p95_mm','ik_p95_mm','jitter_samples') for r in (src,ref,after)],str(path)])
with (out/"06与07同相位评估.csv").open("w",encoding="utf-8-sig",newline="") as file:
    writer=csv.writer(file)
    writer.writerow(["动作","输出","过渡","可行方案数","06原窗最差滑移 m/s","07原窗最差滑移 m/s"]+
                    [f"{label}{metric}" for metric in ("模拟偏差P95 mm","IK修正P95 mm","折返关节帧") for label in ("源","06","07")]+["QA"])
    writer.writerows(rows)
print(len(rows),counts,events)
for i in (6,9,12):
    a=np.array([r[i:i+3] for r in rows if all(x is not None for x in r[i:i+3])])
    print(i,len(a),np.median(a,axis=0),np.mean(a,axis=0),np.sum(a[:,1]-a[:,2]>.01),np.sum(a[:,1]-a[:,2]<-.01))
print([r for r in rows if "P686613_R_throw_2"==r[0]])

