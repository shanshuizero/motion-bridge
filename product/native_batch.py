"""Resource-aware directory runner for product.native_repair. Each FBX owns one SDK process."""
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import mkdtemp

from .batch_resources import HostLoad, MIB, capacity, join_worker_job, worker_job, worker_stats

# Defaults are applied only to batch mode. Explicit files without these flags keep the old layout.
DEFAULTS = {
    "workers": (8, 64, "并行文件上限"),
    "cpu_percent": (60, 100, "CPU 百分比上限"),
    "memory_percent": (75, 100, "内存百分比上限"),
    "worker_memory_mb": (768, 1048576, "每个新任务预留的 MiB"),
    "timeout": (1800, 86400, "单文件超时秒数"),
    "wait_timeout": (300, 86400, "无任务运行且资源不足时最多等待秒数"),
}


def add_options(parser):
    group = parser.add_argument_group("目录批处理（递归，自动续跑，平铺输出 *_fit.fbx）")
    group.add_argument("--batch", action="store_true", default=None, help="显式文件也采用批处理")
    group.add_argument("--dry-run", action="store_true", default=None, help="仅扫描并计算资源预算，不写文件")
    for key, (default, limit, label) in DEFAULTS.items():
        names = ["--" + key.replace("_", "-")]
        if key == "workers":
            names.append("--batch-size")
        group.add_argument(*names, type=int, help=f"{label}，默认 {default}，范围 1–{limit}")
    return (*DEFAULTS, "batch", "dry_run")


def scan(sources, output, reference):
    files = set()
    for raw in sources:
        path = raw.resolve(strict=True)
        if path == output or path.is_relative_to(output):
            raise ValueError(f"输出目录不能包含输入或与输入相同 {path}")
        if path.is_file():
            if path.suffix.lower() != ".fbx":
                raise ValueError(f"需要 FBX 文件 {path}")
            files.add(path)
            continue
        def fail(error):
            raise error
        for root, folders, names in os.walk(path, onerror=fail):
            base = Path(root)
            folders[:] = [d for d in folders if (base/d).resolve() != output]
            files.update((base/n).resolve() for n in names if n.lower().endswith(".fbx"))
    files.discard(reference)
    if not files:
        raise ValueError("没有找到源 FBX")
    counts = Counter(p.stem.casefold() for p in files)
    result = []
    used = set()
    for src in sorted(files, key=lambda p: str(p).casefold()):
        name = src.stem
        if counts[name.casefold()] > 1:
            name += "-" + sha256(str(src).encode()).hexdigest()[:12]
        dst = output/(name+"_fit.fbx")
        if dst in used or dst.resolve() in files or dst.resolve() == reference or dst.is_symlink():
            raise ValueError(f"目标路径冲突 {dst}")
        used.add(dst)
        result.append((src, dst))
    return result


def signature(data):
    from .workflow import PACKAGE, ASSETS, MODELS, file_hash
    digest = sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode())
    def include(path):
        digest.update(path.name.encode())
        digest.update(file_hash(path).encode())
    for module in ("product", "rig_v2", "fbxpipe", "umf"):
        for path in sorted((PACKAGE/module).glob("*.py")):
            include(path)
    paths = [Path(data[k]) for k in ("reference", "verified_report", "candidate_model", "forecast") if data[k]]
    if not data["stable_biped"]:
        paths.append(MODELS/"joint-ranker-quality-v2.npz")
        if not data["forecast"] and (ASSETS/"motion-forecast").is_dir():
            paths.append(ASSETS/"motion-forecast")
    for path in paths:
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    include(child)
        else:
            include(path)
    return digest.hexdigest()


@contextmanager
def exclusive(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output/".native-repair.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"输出目录已被占用 {output}") from exc
        yield


def worker(folder, job):
    # Join the job before importing numpy or loading the FBX SDK.
    join_worker_job(job)
    (folder/"ready").touch()
    from .native_repair import repair_job
    from .workflow import read_json
    try:
        repair_job(read_json(folder/"input.json"), folder/"result",
                   lambda f, text: print(f"{f:.0%} {text}", flush=True))
    finally:
        print(worker_stats(), flush=True)


def launch(folder, job, data):
    from .workflow import write_json, PACKAGE
    write_json(folder/"input.json", data)
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    flags = (["-s"] if sys.flags.no_user_site else []) + (["-E"] if sys.flags.ignore_environment else [])
    cmd = [sys.executable, *flags, "-X", "utf8", "-u", "-m", "product.native_batch", str(folder), job or ""]
    with (folder/"worker.log").open("wb") as stream:
        return subprocess.Popen(cmd, cwd=PACKAGE, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def inspect_previous(src, dst, fingerprint):
    from .workflow import file_hash, read_json
    qa = dst.parent/"qa"/dst.stem
    old = read_json(qa/"quality.json") if (qa/"quality.json").exists() else {}
    if old and old.get("source") != str(src):
        raise ValueError(f"同名结果属于其他源文件 {dst}")
    existing = file_hash(dst) if dst.exists() else None
    if existing and existing not in (old.get("output_sha256"), old.get("pending_previous_sha256")):
        raise ValueError(f"拒绝覆盖未知或已被修改的文件 {dst}")
    source_hash = file_hash(src)
    if (old.get("batch_signature") == fingerprint and old.get("source_sha256") == source_hash
            and existing == old.get("output_sha256") and "pending_previous_sha256" not in old):
        return source_hash, existing, old
    return source_hash, existing, None


def publish(folder, src, dst, expected, previous, fingerprint):
    from .workflow import file_hash, read_json, write_json, publish_directory
    stage = folder/"result"
    quality = read_json(stage/"quality.json")
    if quality["source_sha256"] != expected or file_hash(src) != expected:
        raise ValueError("处理过程中源文件发生变化")
    if (file_hash(dst) if dst.exists() else None) != previous:
        raise ValueError("处理过程中输出文件发生变化")
    review = quality["decision"] == "review"
    rel = "rule-candidate/review-candidate.fbx" if review else "repaired.fbx"
    candidate = stage/rel
    if not candidate.is_file() and not review:
        raise ValueError("求解器未产生输出")
    output_hash = file_hash(candidate) if candidate.is_file() else None
    if quality.get("output_sha256", output_hash) != output_hash:
        raise ValueError("候选文件哈希与回读报告不符")
    if output_hash:
        candidate.replace(folder/"export.fbx")
        for item in quality.get("candidates", []):
            if item.get("candidate_file") == rel:
                item["candidate_file"] = "../../"+dst.name
            if item.get("quality", {}).get("output") == rel:
                item["quality"]["output"] = "../../"+dst.name
        quality["candidate_file"] = "../../"+dst.name
    qa = dst.parent/"qa"/dst.stem
    qa.mkdir(parents=True, exist_ok=True)
    quality.update(batch_signature=fingerprint, output_sha256=output_hash,
                   output=str(dst) if output_hash else None)
    for item in stage.iterdir():
        if item.name != "quality.json":
            if item.is_dir() and not any(item.iterdir()):
                continue
            if item.is_dir() and (qa/item.name).exists():
                shutil.copytree(item, qa/item.name, dirs_exist_ok=True)
            else:
                publish_directory(item, qa/item.name)
    # Journal the previous digest so a crash between the two atomic replaces is recoverable.
    write_json(qa/"quality.json", dict(quality, pending_previous_sha256=previous))
    if output_hash:
        publish_directory(folder/"export.fbx", dst)
    elif previous:
        publish_directory(dst, qa/"previous.fbx")
    write_json(qa/"quality.json", quality)
    return quality


def describe(cpu, total, available):
    return f"CPU={cpu:.1f}% RAM={100*(1-available/total):.1f}% available={available/MIB:.0f}MiB"


def stop(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def schedule(options, data, files, fingerprint, host, maximum, job, log, rows, initial_sample):
    running = {}
    pending = iter(files)
    current = None
    exhausted = False
    waiting = None
    paused = False
    next_report = next_sample = 0.0
    slots = 0
    completed = 0

    def record(src, dst, elapsed, quality=None, error="", reused=False):
        nonlocal completed
        completed += 1
        q = quality or {}
        state = q.get("decision", "failed")
        reason = error or q.get("reason", "")
        audit = next((item["quality"]["plausibility"] for item in q.get("candidates",[])
                      if "plausibility" in item.get("quality",{})),{})
        motion = {label:audit[label]["events"] for label in ("source","final") if label in audit}
        row = dict(source=str(src), decision=state, output=q.get("output") or "", reused=reused,
                   motion=motion,
                   outcome=q.get("outcome",""),export_stage=q.get("export_stage",""),
                   warnings="。".join(q.get("warnings",[])),
                   seconds=round(elapsed, 3), reason=reason, frames=q.get("frames"), fps=q.get("fps"),
                   report=str(dst.parent/"qa"/dst.stem/"quality.json") if quality else "")
        rows[src] = row
        log.log(logging.ERROR if error else logging.INFO,
                "[%d/%d] %s%s %.3fs %s -> %s %s", completed, len(files), "resume " if reused else "",
                state, elapsed, src, row["output"] or "-", reason)
        if completed % 50 == 0:
            print(f"{completed}/{len(files)} 已处理", flush=True)

    try:
        while not exhausted or running:
            for proc, (src, dst, folder, started, expected, previous) in list(running.items()):
                elapsed = time.monotonic()-started
                timeout = proc.poll() is None and elapsed >= options.timeout
                if timeout:
                    stop(proc)
                if proc.returncode is None:
                    continue
                del running[proc]
                try:
                    detail = (folder/"worker.log").read_text(encoding="utf-8", errors="replace")
                    log.info("pid=%s exit=%s %s\n%s", proc.pid, proc.returncode, src, detail.rstrip())
                    if timeout:
                        raise TimeoutError(f"单文件处理超过 {options.timeout} 秒")
                    if proc.returncode:
                        if not (folder/"ready").exists():
                            raise RuntimeError("无法启动受限子进程，请检查日志")
                        raise ValueError(f"进程退出码 {proc.returncode} " + (detail.strip().splitlines() or [""])[-1])
                    quality = publish(folder, src, dst, expected, previous, fingerprint)
                    record(src, dst, elapsed, quality)
                except Exception as exc:
                    log.exception("处理失败 %s", src)
                    record(src, dst, elapsed, error=str(exc))
                    if isinstance(exc, RuntimeError):
                        raise
                finally:
                    shutil.rmtree(folder, ignore_errors=True)

            if current is None and not exhausted:
                pair = next(pending, None)
                if pair is None:
                    exhausted = True
                else:
                    src, dst = pair
                    try:
                        expected, previous, old = inspect_previous(src, dst, fingerprint)
                        if old:
                            record(src, dst, 0, old, reused=True)
                            continue
                        current = src, dst, expected, previous
                    except Exception as exc:
                        log.exception("预检查失败 %s", src)
                        record(src, dst, 0, error=str(exc))
                        continue

            now = time.monotonic()
            if now >= next_sample:
                sample = host.sample() if next_sample else initial_sample
                next_sample = now + 1
                _, slots = capacity(host.cpus, *sample, options, len(running))
                blocked = current is not None and len(running) < maximum and not slots
                if now >= next_report or blocked != paused:
                    log.info("load %s running=%s admit=%s completed=%s/%s %s", describe(*sample),
                             len(running), slots, completed, len(files), "暂停派发" if blocked else "正常")
                    next_report = now + 15
                    paused = blocked
                if blocked and not running:
                    if waiting is None:
                        waiting = now
                    if now-waiting >= options.wait_timeout:
                        raise TimeoutError("系统资源持续不足，停止派发。可用原命令续跑")
                else:
                    waiting = None
            if current and slots > 0:
                src, dst, expected, previous = current
                folder = Path(mkdtemp(prefix=".task-", dir=options.output/"qa"))
                proc = launch(folder, job, dict(data, source=str(src)))
                running[proc] = src, dst, folder, time.monotonic(), expected, previous
                slots -= 1
                current = None
                log.info("start pid=%s running=%d source=%s sha256=%s target=%s", proc.pid,
                         len(running), src, expected, dst)
            elif running or current:
                time.sleep(.2)
    finally:
        for proc, (src, _, folder, *_) in running.items():
            log.warning("中止 pid=%s %s", proc.pid, src)
            stop(proc)
            shutil.rmtree(folder, ignore_errors=True)


def reports(output, files, rows, info):
    from .workflow import write_json
    records = [rows.get(src, dict(source=str(src), decision="pending")) for src, _ in files]
    counts = Counter(r["decision"] for r in records)
    code = 130 if info.get("interrupted") else (2 if counts["pending"] or counts["failed"] or info.get("error")
                                                else int(counts["review"] > 0))
    info.update(total=len(files), counts=dict(counts), reused=sum(bool(r.get("reused")) for r in records),
                exported=sum(bool(r.get("output")) for r in records), exit_code=code,
                review_without_fbx=sum(r["decision"] == "review" and not r["output"] for r in records))
    info["outcomes"] = dict(Counter(r["outcome"] for r in records if r.get("outcome")))
    info["warnings"] = sum(bool(r.get("warnings")) for r in records)
    write_json(output/"summary.json", info)
    columns = dict(source="源动画", decision="状态", output="输出文件", reused="复用", seconds="本次耗时秒",
                   reason="原因", frames="帧数", fps="帧率", report="质量报告",
                   outcome="处理结果",export_stage="输出版本",warnings="校验提示")
    states = dict(repaired="已修复", unchanged="保持原样", review="待复核", failed="失败", pending="未处理")
    labels = dict(verified="修复通过",partial="部分修复",original="保留原样",fallback="发生回退",
                  source="源动画",initial="初步修复",height="骨盆高度补偿",stance="单脚换重")
    for name, which in (("清单", None), ("待复核", "review"), ("失败", "failed"), ("校验提示","warnings")):
        path = output/(name+".csv")
        tmp = path.with_suffix(".csv.partial")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns.values())
            for r in records:
                if which is None or r["decision"] == which or (which=="warnings" and r.get("warnings")):
                    display = dict(r,decision=states[r["decision"]])
                    for k in ("outcome","export_stage"):
                        display[k] = labels.get(r.get(k),"")
                    writer.writerow([display.get(k) for k in columns])
        tmp.replace(path)
    path = output/"全身评估.csv"
    tmp = path.with_suffix(".csv.partial")
    with tmp.open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["源动画","输出文件","阶段","复核信号","关节或侧别","起始帧","结束帧","重点帧","数值","单位","质量报告"])
        for r in records:
            for label,events in r.get("motion",{}).items():
                for e in events:
                    writer.writerow([r["source"],r["output"],"源" if label=="source" else "输出",
                                     e["issue"],e["chain"],e["start"],e["end"],e["worst"],
                                     round(e["value"],6),e["unit"],r["report"]])
    tmp.replace(path)
    return code


def run_batch(options, data):
    for key, (default, limit, label) in DEFAULTS.items():
        value = getattr(options, key)
        if value is None:
            setattr(options, key, default)
        elif not 1 <= value <= limit:
            raise ValueError(f"{label} 应在 1–{limit} 之间")
    output = options.output = options.output.resolve()
    files = scan(options.sources, output, Path(data["reference"]) if data["reference"] else None)
    host = HostLoad()
    fingerprint = signature(data)
    time.sleep(.25)
    sample = host.sample()
    maximum, free = capacity(host.cpus, *sample, options)
    settings = {k:getattr(options, k) for k in DEFAULTS}
    print(f"FBX={len(files)} | {host.cpus} CPU | {describe(*sample)} | 并行上限={maximum} 当前可启动={free}",
          flush=True)
    if not maximum:
        raise ValueError("内存预算不足一个任务，请检查 --worker-memory-mb 与 --memory-percent")
    if options.dry_run:
        print("仅预检，未执行修复。", settings, output)
        return 0
    with exclusive(output):
        (output/"qa").mkdir(exist_ok=True)
        (output/"logs").mkdir(exist_ok=True)
        log_path = output/"logs"/datetime.now().strftime("repair-%Y%m%d-%H%M%S-%f.log")
        print(f"日志 {log_path}", flush=True)
        log = logging.Logger("native-batch", logging.INFO)
        stream = logging.FileHandler(log_path, encoding="utf-8")
        stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(stream)
        started = time.monotonic()
        info = dict(start=datetime.now().isoformat(), log=str(log_path), settings=settings,
                    cpus=host.cpus, ram_bytes=sample[1], max_workers=maximum, signature=fingerprint,
                    command=sys.argv, python=sys.executable)
        rows = {}
        try:
            log.info("start %s files=%s %s", json.dumps(info, ensure_ascii=False), len(files), describe(*sample))
            with worker_job(options.cpu_percent, int(sample[1]*options.memory_percent/100)) as job:
                log.info("worker_job=%s", job)
                schedule(options, data, files, fingerprint, host, maximum, job, log, rows, sample)
        except KeyboardInterrupt:
            log.warning("用户中断")
            info["interrupted"] = True
        except Exception as exc:
            log.exception("批处理停止")
            info["error"] = str(exc)
            print(exc, file=sys.stderr)
        finally:
            info.update(finish=datetime.now().isoformat(), seconds=round(time.monotonic()-started, 3))
            try:
                code = reports(output, files, rows, info)
                log.info("finish %s", json.dumps(info, ensure_ascii=False))
            except Exception:
                log.exception("汇总写入失败，请关闭已打开的 CSV 后重试")
                raise
            finally:
                stream.close()
        print(f"状态 {info['counts']} | FBX {info['exported']} | 复用 {info['reused']} | {output}")
        return code


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2] or None)

