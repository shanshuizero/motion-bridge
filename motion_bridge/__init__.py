"""Public API. Jobs run in a child interpreter, isolated from the caller's imports."""
from dataclasses import dataclass
from pathlib import Path
import json
import subprocess
import sys

__version__ = "1.0.0"


@dataclass(frozen=True)
class RepairResult:
    status: str
    output_fbx: Path | None
    quality_report: Path
    summary: dict
    exit_code: int


class MotionBridge:
    def repair(self, source, output, skin_reference=None, solver="native",
               video="none", html=False, workers=None, legpad_sources=None):
        folder=Path(output).resolve()
        command=[sys.executable,"-X","utf8","-m","motion_bridge","repair",
                 str(Path(source).resolve()),"--output",str(folder),"--solver",solver,"--video",video]
        for option,value in [("--skin-reference",skin_reference),("--workers",workers),
                             ("--legpad-sources",legpad_sources)]:
            if value is not None:
                command.extend([option,str(value)])
        if html:
            command.append("--html")
        summary=folder/"summary.json"
        before=summary.stat().st_mtime_ns if summary.is_file() else None
        code=subprocess.call(command)
        if code not in (0,1) or not summary.exists() or summary.stat().st_mtime_ns==before:
            raise subprocess.CalledProcessError(code or 2,command)
        info=json.loads(summary.read_bytes())
        profile=summary
        fit=None
        status="review" if code else "ok"
        if Path(source).is_file():
            import csv
            with (folder/"清单.csv").open(encoding="utf-8-sig") as stream:
                row=next(csv.DictReader(stream))
            if row["输出文件"]:
                fit=Path(row["输出文件"])
            if row["质量报告"]:
                profile=Path(row["质量报告"])
                status=json.loads(profile.read_bytes())["decision"]
        return RepairResult(status,fit,profile,info,code)
