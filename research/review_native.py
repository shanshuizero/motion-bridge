"""Build two offline animator review pages and import identity-checked review exports."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote
import numpy as np

from research.native_labels import expand


def load(path):
    return json.loads(path.read_bytes())


def build(root):
    manifest=load(root/"manifest.json")
    cases={r["sha256"]:r for r in manifest["cases"]}
    dest=root/"review"
    poses=dest/"poses"
    poses.mkdir(parents=True,exist_ok=True)
    for sha,row in cases.items():
        with np.load(root/"evidence"/(sha+".npz"),allow_pickle=False) as evidence:
            p=evidence["position_m"]
            mask=evidence["point_valid"]
            y=p[...,1][:,mask]
            lo=float(y.min())
            scale=306/max(float(y.max()-lo),.01)
            packet=dict(p=p.astype("d").round(6).tolist(),mask=mask.tolist(),scale=scale,minY=lo,t=evidence["timestamps"].tolist())
        (poses/(sha+".js")).write_text("window.reviewPacket="+json.dumps(packet,separators=(",",":"))+";",encoding="utf8")
    template=Path(__file__).with_name("review_native.html").read_text(encoding="utf8")
    for reader in ("A","B"):
        queue=[]
        for entry in load(root/"review-queue.json"):
            if entry["assignment"]!=reader:
                continue
            row=cases[entry["sha256"]]
            relative=os.path.relpath(Path(manifest["library"])/row["source"],dest).replace(os.sep,"/")
            queue.append(dict(**entry,href=quote(relative),mapping=row["mapping"],
                              template=load(root/"annotations"/reader/(row["sha256"]+".json"))))
        js=f"queue-{reader}.js"
        (dest/js).write_text("const queue="+json.dumps(queue,ensure_ascii=False)+";",encoding="utf8")
        (dest/f"{reader}.html").write_text(template.replace("QUEUE_FILE",js),encoding="utf8")


def import_review(root,path):
    import hashlib
    label=load(path)
    sha=label["sha256"]
    if label.get("assignment") not in ("A","B"):
        raise ValueError("Unknown review assignment")
    row=next((r for r in load(root/"manifest.json")["cases"] if r["sha256"]==sha),None)
    if not row or expand(label,row) is None:
        raise ValueError("Unknown source or incomplete review")
    destination=root/"annotations"/label["assignment"]/(sha+".json")
    old=load(destination)
    if old["assignment"]!=label["assignment"] or label["skeleton_fingerprint"]!=row["fingerprint"]:
        raise ValueError("Review fingerprint mismatch")
    if label==old:
        return
    # Keep previous decisions for independent blind-test audit and adjudication.
    history=root/"review-history"/label["assignment"]/sha
    history.mkdir(parents=True,exist_ok=True)
    data=destination.read_bytes()
    (history/(hashlib.sha256(data).hexdigest()+".json")).write_bytes(data)
    temp=destination.with_suffix(".import")
    temp.write_bytes(path.read_bytes())
    temp.replace(destination)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--import-review",type=Path,nargs="+")
    args=parser.parse_args()
    if args.import_review:
        for path in args.import_review:
            import_review(args.folder,path)
    else:
        build(args.folder)

