"""Generate the 09 acceptance review with fixed 08 support windows and three tracking probes."""
from pathlib import Path
import json
import csv
import argparse
import numpy as np
from product.workflow import read_json,file_hash


def build(out):
    profile=read_json(out/"rigid/profile.json")
    rows=[]
    for p in sorted((out/"qa").glob("*/quality.json")):
        q=read_json(p)
        r=read_json(out/"rigid"/(Path(q['source']).stem+".json"))
        src,a,b=[r['versions'][k] for k in ('src','v8','v9')]
        if b["sha"]!=q["output_sha256"] or r["sha256"]!=q["source_sha256"] or any(
                v["sha"]!=file_hash(Path(v["path"])) for v in (src,a,b)):
            raise ValueError("Stale readback "+str(p))
        r.update(flags=sorted({e["kind"] for e in r["events"]}),warnings=q["warnings"],audit=str(p),
                 delta=b["rigid"]["p95"]-a["rigid"]["p95"],
                 change=b["slip"]-a["slip"] if b["slip"] is not None else None)
        r["slide_diff"]=[abs(b["measurements"][i]-src["measurements"][i]) for i,e in enumerate(r["events"]) if e["kind"]=="slide"]
        r["normal"]=[i for i,(_,lo,stop) in enumerate(r["windows"]) if not any(
            e["kind"]=="slide" and lo<=e["stop"] and stop-1>=e["start"] for e in r["events"])]
        if r["gear"]:
            occupied=np.array(a["pad"])<-.5
            r["gap"]=float(np.max(np.array(b["pad"])[occupied])) if occupied.any() else None
        rows.append(r)
    def directions(values,epsilon):
        x=np.array(values)
        return [int(sum(x<-epsilon)),int(sum(abs(x)<=epsilon)),int(sum(x>epsilon))]
    def med(v):return float(np.median(v)) if v else None
    metrics={}
    for key in ("src","v8","v9"):
        vs=[r["versions"][key] for r in rows]
        slips=[v["slip"] for v in vs if v["slip"] is not None]
        pads=[v for v in vs if "pad" in v]
        metrics[key]=dict(p95=med([v["rigid"]["p95"] for v in vs]),
            legacy=med([v["rigid"]["legacy_p95"] for v in vs]),
            same=med([v["rigid"]["same_initial_p95"] for v in vs if "same_initial_p95" in v["rigid"]]),
            pad=min([v["pad_min"] for v in pads],default=None),
            penetration=sum(v["penetration"] for v in pads),slip=med(slips),ok=sum(s<=.05 for s in slips),
            jerk=sum(not v["jerk_ok"] for v in vs),extra=sum(v["extra"] for v in vs))
    regular=[(r,i) for r in rows if r["slide_diff"] for i in r["normal"]]
    slide=[v for r in rows for v in r["slide_diff"]]
    stats=dict(n=len(rows),valid=sum(r["change"] is not None for r in rows),metrics=metrics,
          rigid=directions([r["delta"] for r in rows],1.),
          control=directions([r["versions"]["v9"]["rigid"]["p95"]-r["versions"]["v9"]["rigid"]["legacy_p95"] for r in rows],1.),
          slip=directions([r["change"] for r in rows if r["change"] is not None],.001),
          ordinary=directions([r["versions"]["v9"]["slips"][i]-r["versions"]["v8"]["slips"][i] for r,i in regular],.001),
          ordinary_n=len(regular),slide_n=len(slide),slide_error=max(slide,default=None),
          gear=sum(r["gear"] for r in rows),gap=max([r["gap"] for r in rows if r.get("gap") is not None],default=None),
          geometry=max(v["rigid"]["geometric_mm"] for r in rows for v in r["versions"].values()),
          events={k:[sum(k in r["flags"] for r in rows),sum(e["kind"]==k for r in rows for e in r["events"])]
                  for k in ["pad","level","lower_unknown","slide","roll"]},
          outcomes=read_json(out/"summary.json")["outcomes"])
    with (out/"验收明细.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["名称","版本","路径","SHA256","最差原窗RMS_mps","原控制器P95_mm","同初速新控制器P95_mm","新控制器含预估初速P95_mm","最大误差帧","护具最低mm","护具最差帧","穿地采样数","新增膝跳变","膝jerk合规","09复核提示"])
        for r in rows:
            for k,v in r["versions"].items():
                d=v["rigid"]
                writer.writerow([r["name"],k,v["path"],v["sha"],v["slip"],d["legacy_p95"],d.get("same_initial_p95"),
                    d["p95"],d["peak_frame"],v.get("pad_min"),v.get("pad_worst"),v.get("penetration"),v["extra"],v["jerk_ok"],r["reason"]])
    with (out/"支撑及滑行.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["名称","测量","侧","首帧","末帧","源","08","09"])
        for r in rows:
            for i,(s,a,b) in enumerate(r["windows"]):
                writer.writerow([r["name"],"普通窗RMS_mps" if i in r["normal"] else "与滑行相交RMS_mps",s,a,b-1,*[v["slips"][i] for v in r["versions"].values()]])
            for i,e in enumerate(r["events"]):
                if e["kind"]=="slide":
                    writer.writerow([r["name"],"滑行骨盆水平首末距离_mm",e["side"],e["start"],e["stop"],*[v["measurements"][i] for v in r["versions"].values()]])
    template=Path(__file__).with_name("native_acceptance.html").read_text(encoding="utf8")
    payload=json.dumps(dict(stats=stats,profile=profile,rows=rows),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    (out/"09测试与验收.html").write_text(template.replace("__DATA__",payload.replace("</","<\\/")),encoding="utf8")
    (out/"acceptance.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf8")
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    build(parser.parse_args().out)

