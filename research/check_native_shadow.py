"""Verify the packaged worker rejects an intentionally wrong all-flat classifier on the throw fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import torch


class AllFlat(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bias",torch.tensor([-12.,-12.,12.,-12.,12.,-12.,-12.,-12.,-12.,-12.,-12.,12.,12.]))

    def forward(self,x):
        return x[:,:,:1]*0+self.bias


def verify(root):
    def write(path,data):
        path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")

    def read(path):
        return json.loads(path.read_bytes())

    preview=root/"windows-preview"
    package=read(preview/"verification.json")
    engine=Path(package["engine"])
    qpath=Path(package["cases"][0]["quality"])
    q=read(qpath)
    with TemporaryDirectory(dir=preview) as temp:
        folder=Path(temp)
        stage=folder/"staging"
        stage.mkdir()
        path=folder/"native-evidence-candidate.onnx"
        torch.onnx.export(AllFlat(),torch.zeros(2,18,220),path,opset_version=17,dynamo=False,
                          input_names=["normalized_features"],output_names=["logits"],
                          dynamic_axes={"normalized_features":{0:"batch",1:"time"},"logits":{0:"batch",1:"time"}})
        norm=folder/"feature-normalization.npz"
        shutil.copyfile(root/"models/feature-normalization.npz",norm)
        write(path.with_suffix(".json"),dict(schema="native-repair-supervised@1",
              onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),normalization_sha256=hashlib.sha256(norm.read_bytes()).hexdigest(),
              faults=["slide","penetration","jitter","pole_flip","terminal_axis","rhythm"]))
        profile=read(qpath.parent/"profile.json")
        profile["confirmed"]=True
        annotation=dict(sha256=q["source_sha256"],take=q["take"],status="confirmed",reviewer="engineering_fixture_only",
                        intervals=[dict(side=w["side"],start=w["frames"][0],end=w["frames"][1],
                                        values=dict(phase="flat",allow_sliding=0))
                                   for w in q["candidates"][0]["quality"]["after"]["windows"]])
        write(folder/"request.json",dict(action="native_repair",inputs=dict(source=q["source"],profile=profile,
              ground_y_m=0,annotation=annotation,candidate_model=str(folder))))
        subprocess.run([str(engine/"python/python.exe"),"-s","-E","-B","-m","product.service","worker",str(folder)],
                       cwd=engine,check=True)
        out=read(stage/"quality.json")
        candidate=out["supervised_candidate"]
        if not (stage/"model-candidate/proposal.npz").is_file() or candidate["decision"]!="review" or not (stage/"repaired.fbx").is_file():
            raise AssertionError(candidate)
        write(preview/"shadow-fixture.json",dict(kind="programmed_all_flat_engineering_fixture",source_sha256=q["source_sha256"],
              rule_result=out["decision"],model_output=candidate["decision"],reason=candidate.get("reason"),training_sample=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    verify(parser.parse_args().root.resolve())
