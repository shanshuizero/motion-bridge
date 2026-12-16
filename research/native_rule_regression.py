"""Run the packaged baseline on eligible training clips without using any blind recording."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time


def run(root, workers):
    def load(path):
        return json.loads(path.read_bytes())
    manifest=load(root/"manifest.json")
    package=load(root/"windows-preview/verification.json")
    engine=Path(package["engine"])
    dest=root/"rule-training-regression"/package["installer_sha256"][:12]
    dest.mkdir(parents=True,exist_ok=True)
    evidence={r["source"]:r for r in load(root/"evidence-report.json")}
    cases=[r for r in manifest["cases"] if r["split"]=="train" and not evidence[r["source"]].get("contact_rig_issue")
           and .15<=evidence[r["source"]]["leg_length_m"]<=2.3]
    def execute(row):
        job=dest/row["sha256"]
        if (job/"selected-take").exists():
            job=job/"selected-take"
        previous=job/"staging/quality.json"
        if previous.is_file():
            q=load(previous)
            if q["source_sha256"]==row["sha256"] and q.get("take")==row["take"]:
                return dict(source=row["source"],sha256=row["sha256"],family=row["family"],frames=row["frames"],
                            take=row["take"],decision=q["decision"],reason=q.get("reason"),
                            quality=str(previous.relative_to(root)))
            job=job/"selected-take"
        stage=job/"staging"
        stage.mkdir(parents=True,exist_ok=True)
        request=dict(action="native_repair",inputs=dict(source=str(Path(manifest["library"])/row["source"]),
                                                       take=row["take"],ground_y_m=0))
        (job/"request.json").write_text(json.dumps(request),encoding="utf8")
        started=time.monotonic()
        with (job/"worker.log").open("wb") as log:
            result=subprocess.run([str(engine/"python/python.exe"),"-s","-E","-B","-m","product.service","worker",str(job)],
                                  cwd=engine,stdout=log,stderr=subprocess.STDOUT)
        entry=dict(source=row["source"],sha256=row["sha256"],family=row["family"],frames=row["frames"],take=row["take"],
                   seconds=round(time.monotonic()-started,3))
        if result.returncode:
            failure=job/"failure.json"
            return dict(entry,decision="worker_error",reason=load(failure)["error"] if failure.exists() else str(result.returncode))
        q=load(stage/"quality.json")
        if q["source_sha256"]!=row["sha256"]:
            raise ValueError("Source changed during baseline")
        return dict(entry,decision=q["decision"],reason=q.get("reason"),quality=str((stage/"quality.json").relative_to(root)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(execute,cases))
    report=dict(split="train",surface_assumption="world Y=0 m",installer_sha256=package["installer_sha256"],
                decisions=dict(Counter(r["decision"] for r in rows)),cases=rows)
    (dest/"index.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(report["decisions"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    run(args.root.resolve(),args.workers)
