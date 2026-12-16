"""Build a self-contained review page from independent FBX readbacks."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def compare(root):
    folder=root/"rigid"
    profile=read(folder/"profile.json")
    rows=[]
    for p in sorted((root/"qa").glob("*/quality.json")):
        q=read(p)
        row=read(folder/(Path(q["source"]).stem+".json"))
        v=row["versions"]
        audit=q["candidates"][0]["quality"]
        if (v["v8"]["sha"]!=q["output_sha256"] or row["sha256"]!=q["source_sha256"] or
                len(row["events"])!=len(audit["contact_intent"]["events"]) or
                row["reason"]!=q["reason"]):
            raise ValueError(f"Re-run tracking on latest outputs: {p}")
        row["warnings"]=q["warnings"]
        row["audit"]=str(p)
        row["flags"]=sorted({e["kind"] for e in row["events"]})
        row["delta"]=None
        row["change"]=None
        if "v7" in v:
            row["delta"]=v["v8"]["rigid"]["p95"]-v["v7"]["rigid"]["p95"]
            if v["v7"]["slip"] is not None:
                row["change"]=v["v8"]["slip"]-v["v7"]["slip"]
        rows.append(row)
    common=[r for r in rows if r["delta"] is not None]
    valid=[r for r in common if r["change"] is not None]
    metrics={}
    for key in ("src","v7","v8"):
        v=[x["versions"][key] for x in common]
        slip=[x["slip"] for x in v if x["slip"] is not None]
        metrics[key]=dict(p95=float(np.median([x["rigid"]["p95"] for x in v])),
            slip=float(np.median(slip)) if slip else None,ok=sum(s<=.05 for s in slip),
            jerk=sum(not x["jerk_ok"] for x in v),extra=sum(x["extra"] for x in v))
    def direction(key,eps):
        vals=np.array([x[key] for x in rows if x[key] is not None])
        return [int(sum(vals<-eps)),int(sum(abs(vals)<=eps)),int(sum(vals>eps))]
    stats=dict(n=len(rows),common=len(common),valid=len(valid),metrics=metrics,rigid=direction("delta",1.),
               slip=direction("change",.001),geometry=max(v["rigid"]["geometric_mm"] for x in rows for v in x["versions"].values()),
               outcomes=read(root/"summary.json")["outcomes"],
               events={k:[sum(k in x["flags"] for x in rows),sum(e["kind"]==k for x in rows for e in x["events"])]
                       for k in ["pad","level","lower_unknown","slide","roll"]})
    stats["retention"]={}
    with (root/"接触帧段.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["动作","候选","部位","首帧","末帧","整帧测量","源","07","08"])
        for kind in stats["events"]:
            values=[]
            for row in rows:
                for i,e in enumerate(row["events"]):
                    if e["kind"]!=kind:
                        continue
                    v=row["versions"]
                    a,b,c=[v[k]["measurements"][i] if k in v else None for k in ("src","v7","v8")]
                    measure=dict(roll="俯仰变化_deg",slide="骨盆水平端点位移_mm",pad="护具高度中位数_mm").get(kind,"鞋底高度中位数_mm")
                    writer.writerow([row["name"],kind,e["side"],e["start"],e["stop"],measure,a,b,c])
                    if b is not None:
                        values.append([abs(b-a),abs(c-a)])
            if values:
                stats["retention"][kind]=[len(values),*np.median(values,axis=0).tolist(),*np.max(values,axis=0).tolist()]
    with (root/"独立对照.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(["动作","版本","FBX","源SHA256","输出SHA256","帧数","帧率","支撑窗数","最差窗RMS_mps",
            "刚体跟踪P95_mm","根跟踪P95_mm","几何均差_mm","最差帧","新增膝跳变","膝jerk合规","意图候选","08处理","08复核原因"])
        for x in rows:
            for k,v in x["versions"].items():
                d=v["rigid"]
                writer.writerow([x["name"],k,v["path"],x["sha256"],v["sha"],x["frames"],x["fps"],len(x["windows"]),
                    v["slip"],d["p95"],d["root"],d["geometric_mm"],d["peak_frame"],v["extra"],v["jerk_ok"],
                    " ".join(x["flags"]),x["outcome"],x["reason"]])
    template=Path(__file__).with_name("native_review.html").read_text(encoding="utf8")
    payload=json.dumps(dict(stats=stats,profile=profile,rows=rows),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    (root/"对照报告.html").write_text(template.replace("__DATA__",payload.replace("</","<\\/")),encoding="utf8")
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    compare(parser.parse_args().out)
