"""Produce the offline 10 acceptance report and reproducible, paired measurements."""
from pathlib import Path
import json
import csv
import argparse
import numpy as np
from product.workflow import read_json,file_hash

VERSIONS=("src","v9","v10")


def directions(values,epsilon):
    x=np.array(values)
    return [int(sum(x<-epsilon)),int(sum(abs(x)<=epsilon)),int(sum(x>epsilon))]


def gap(spans,key,overlap=False):
    total=error=0
    for s in spans:
        n=s["overlap"] if overlap else s["stop"]-s["start"]
        if n:
            error+=s[key]["overlap" if overlap else "gap"]*n
            total+=n
    return error/total if total else None


def build(out):
    rows=[]
    profile=read_json(out/"rigid/profile.json")
    for p in sorted((out/"qa").glob("*/quality.json")):
        q=read_json(p)
        r=read_json(out/"rigid"/(Path(q["source"]).stem+".json"))
        src,a,b=[r["versions"][k] for k in VERSIONS]
        if r["gear"] or r["ik"].get("spans"):
            if not r.get("shoe_samples"):
                raise ValueError("Missing side-specific shoe validation "+str(p))
        if b["sha"]!=q["output_sha256"] or r["sha256"]!=q["source_sha256"] or any(
                v["sha"]!=file_hash(Path(v["path"])) for v in (src,a,b)):
            raise ValueError("Stale readback "+str(p))
        r.update(flags=sorted({e["kind"] for e in r["events"]}),warnings=q["warnings"],audit=str(p),
                 delta=b["rigid"]["p95"]-a["rigid"]["p95"],
                 change=b["slip"]-a["slip"] if b["slip"] is not None else None)
        r["slide_diff"]=[abs(b["measurements"][i]-src["measurements"][i]) for i,e in enumerate(r["events"]) if e["kind"]=="slide"]
        spans=r["ik"].get("spans",[])
        for key in VERSIONS:
            r["versions"][key].update(gap=gap(spans,key),overlap=gap(spans,key,True))
        r["worse"]=any(s["v10"]["gap"]>s["v9"]["gap"]+1 for s in spans)
        rows.append(r)
    spans=[s for r in rows for s in r["ik"].get("spans",[])]
    def med(v):return float(np.median(v)) if v else None
    metrics={}
    for key in VERSIONS:
        vs=[r["versions"][key] for r in rows]
        slips=[v["slip"] for v in vs if v["slip"] is not None]
        pads=[v for v in vs if "pad" in v]
        metrics[key]=dict(p95=med([v["rigid"]["p95"] for v in vs]),
            gap=gap(spans,key),overlap=gap(spans,key,True),pad=min([v["pad_min"] for v in pads],default=None),
            penetration=sum(v["penetration"] for v in pads),slip=med(slips),ok=sum(s<=.05 for s in slips),
            jerk=sum(not v["jerk_ok"] for v in vs),extra=sum(v["extra"] for v in vs))
    slide=[v for r in rows for v in r["slide_diff"]]
    active=[x["ik"] for x in rows if x["ik"]["applied"]]
    stats=dict(n=len(rows),valid=sum(r["change"] is not None for r in rows),metrics=metrics,
          rigid=directions([r["delta"] for r in rows],1.),
          slip=directions([r["change"] for r in rows if r["change"] is not None],.001),
          applied=len(active),vertical=sum(v["vertical"] for v in active),span_n=len(spans),
          shoe_check=sum(r.get("shoe_samples",0) for r in rows),
          shoe_worse=sum(r.get("shoe_regressions",0) for r in rows),
          span_files=sum(bool(r["ik"].get("spans")) for r in rows),
          simultaneous=sum(s["overlap"] for s in spans),
          simultaneous_files=sum(r["versions"]["v10"]["overlap"] is not None for r in rows),
          upper=max((x["max_upper_mm"] for x in active),default=None),
          intervals=directions([s["v10"]["gap"]-s["v9"]["gap"] for s in spans],1.),
          slide_n=len(slide),slide_error=max(slide,default=None),
          gear=sum(r["gear"] for r in rows),
          geometry=max(v["rigid"]["geometric_mm"] for r in rows for v in r["versions"].values()),
          events={k:[sum(k in r["flags"] for r in rows),sum(e["kind"]==k for r in rows for e in r["events"])]
                  for k in ["pad","level","lower_unknown","slide","roll"]},
          outcomes=read_json(out/"summary.json")["outcomes"])
    with (out/"联合求解明细.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["名称","版本","路径","SHA256","原窗最差RMS_mps","近地鞋底平均绝对高度_mm","护具近地时鞋底平均绝对高度_mm","跟踪P95_mm","最大误差帧","护具最低mm","护具最差帧","穿地采样数","新增膝跳变","膝jerk合规","10采用联合IK","10强度","10上身峰值mm","10跳过原因","10复核提示"])
        for r in rows:
            ik=r["ik"]
            for k,v in r["versions"].items():
                d=v["rigid"]
                writer.writerow([r["name"],k,v["path"],v["sha"],v["slip"],v["gap"],v["overlap"],d["p95"],d["peak_frame"],
                    v.get("pad_min"),v.get("pad_worst"),v.get("penetration"),v["extra"],v["jerk_ok"],ik["applied"],
                    ik.get("strength"),ik.get("max_upper_mm"),ik.get("reason"),r["reason"]])
    with (out/"联合支撑窗.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["名称","测量","侧","首帧","末帧","源","09","10"])
        for r in rows:
            for i,(s,a,b) in enumerate(r["windows"]):
                writer.writerow([r["name"],"冻结窗滑移RMS_mps",s,a,b-1,*[r["versions"][k]["slips"][i] for k in VERSIONS]])
            for s in r["ik"].get("spans",[]):
                for col in ["gap","overlap","maximum","minimum"]:
                    if col=="overlap" and not s["overlap"]:continue
                    writer.writerow([r["name"],col+"_mm",s["side"],s["start"]/4,(s["stop"]-1)/4,*[s[k][col] for k in VERSIONS]])
    template=Path(__file__).with_name("native_multi.html").read_text(encoding="utf8")
    payload=json.dumps(dict(stats=stats,profile=profile,rows=rows),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    (out/"10多接触IK测试与反馈.html").write_text(template.replace("__DATA__",payload.replace("</","<\\/")),encoding="utf8")
    (out/"acceptance.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf8")
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    build(parser.parse_args().out)

