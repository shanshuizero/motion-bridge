import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { isTauri } from "@tauri-apps/api/core";
import { Quaternion } from "three";
import {
  ArrowDownToLine, ArrowLeft, ArrowRight, Bone, Check, ChevronDown, Crosshair, FolderOpen,
  GitBranch, Link2, LoaderCircle, Pause, Play, ScanLine, SlidersHorizontal, Spline, Workflow,
} from "lucide-react";
import { exportFile, file, json, openJobFolder, pickSource, request, showWindow, track } from "./api";
import { Viewport } from "./Viewport";
import { StandardEditor } from "./StandardEditor";
import { applyLocalRotations, displayReference, localTransform, xyzDegrees, xyzRotation,
  type Rotation, type RotationSpace, type SkeletonView, type ViewKind } from "./rigView";
import "./style.css";

type Profile = { mapping: Record<string, string>; confirmed: boolean; fingerprint: string; root: string; standard_version?:string;
  reference_rotations?: Record<string, Rotation> };
type Skeleton = { names: string[]; parents: number[] };
type Rest = Skeleton & { positions: number[][]; axes?: number[][][] };
type TposeJoint = {source: string; target: string; native_offset_m: number; calibrated_offset_m: number;
  native_axis_deg?: number; calibrated_axis_deg?: number};
type Tpose = {scale: number; method: string; take: string; sample_count: number; source: string;
  joints: Record<string,TposeJoint>; terminals: Record<string,{method:string; stance_samples?:number}>};
type Inspection = { source: string; takes: { name: string }[]; roots: string[]; root?: string;
  root_candidates?: {name:string;joints:number}[]; root_selection?: string;
  requires_root?: boolean; profile?: Profile; slots?: string[]; diagnostics?: {
    family?: string; error?: string; sources?: Record<string, string>;
    chains?: Record<string, {nodes: string[]; score: number}[]>;
  };
  source_skeleton?: Rest; native_skeleton?: Rest; canonical_skeleton?: Rest;
  canonical_mapping?: Record<string,string>; tpose?: Tpose };
type Preview = { frames: number; take: string; fps: string; source: string; views: Record<string, Skeleton>;
  axes?: string[]; canonical_slots?: Record<string, string>; held?: string[];
  v2_reference_local_xyzw?: Rotation[];
  bake_plan?: { target_slots: Record<string, string> } };
type DccEvent = { type: string; session?: string; sender?: string; event?: string; host?: string; payload?: Record<string, unknown> };
type Session = { host: string; scene: string; writing_job?: string };
type RigProfile = { contract?: { modes?: string[] }; host?: string; [key: string]: unknown };
const COLORS = { source: 0xf57b77, v2: 0x73aaf8, target: 0x79d6ac };
const leaf = (name: string) => name.split(/[\\/]/).at(-1) || name;
const degrees = ["X", "Y", "Z"];
const sessionKey = "motion-bridge-workbench@1";
type WorkspaceRecord = { inspection?: Inspection; mapping: Record<string, string>; confirmed: boolean;
  referenceRotations?: Record<string, Rotation>;
  take: string; versions: string[]; revision: number };
function workspaceRecord(): WorkspaceRecord | undefined {
  try { return JSON.parse(localStorage.getItem(sessionKey) || "null") || undefined; }
  catch { return undefined; }
}

function App() {
  const initialWindow = new URLSearchParams(location.search).get("window");
  const [saved] = useState(workspaceRecord);
  const [tab, setTab] = useState(initialWindow === "pose" ? "pose" : "mapping");
  const [path, setPath] = useState(saved?.inspection?.source || "");
  const [inspection, setInspection] = useState<Inspection | undefined>(saved?.inspection);
  const [take, setTake] = useState(saved?.take || "");
  const [mapping, setMapping] = useState<Record<string, string>>(saved?.mapping || {});
  const [referenceRotations, setReferenceRotations] = useState(saved?.referenceRotations ?? saved?.inspection?.profile?.reference_rotations ?? {});
  const [confirmed, setConfirmed] = useState(saved?.confirmed || false);
  const [repairGround, setRepairGround] = useState(false);
  const [groundHeight, setGroundHeight] = useState("0");
  const [repairScale, setRepairScale] = useState(false);
  const [skinReference,setSkinReference] = useState("");
  const [stableBiped,setStableBiped] = useState(false);
  const [allowSliding, setAllowSliding] = useState(false);
  const [repairResult, setRepairResult] = useState<{id:string;save:boolean;source:string;take:string}>();
  const useStable = !!skinReference.trim() && stableBiped && !allowSliding && repairGround && Number(groundHeight)===0;
  useEffect(()=>setRepairResult(undefined),[skinReference,useStable,repairGround,groundHeight,allowSliding,repairScale]);
  useEffect(()=>{setRepairGround(false);setRepairScale(false);setGroundHeight("0");setAllowSliding(false);
    setRepairResult(undefined);},[inspection?.source,take]);
  const [query, setQuery] = useState("");
  const [mappingJoint, setMappingJoint] = useState(saved?.inspection?.source_skeleton?.names[0] || "");
  const [poseJoint, setPoseJoint] = useState("");
  const selected = tab === "mapping" ? mappingJoint : poseJoint;
  const [preview, setPreview] = useState<Preview>();
  const [poseViews, setPoseViews] = useState<SkeletonView[]>([]);
  const [clock, setClock] = useState<Float64Array>();
  const [versions, setVersions] = useState<string[]>(saved?.versions || []);
  const [revision, setRevision] = useState(saved?.revision ?? -1);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [job, setJob] = useState("");
  const [busy, setBusy] = useState(false);
  const [label, setLabel] = useState("准备就绪");
  const [error, setError] = useState("");
  const [connection, setConnection] = useState(false);
  const [sessions, setSessions] = useState<Record<string, Session>>({});
  const [host, setHost] = useState("");
  const [rig, setRig] = useState<RigProfile>();
  const [bake, setBake] = useState("");
  const pendingWrite = useRef<{session:string;job:string} | undefined>(undefined);
  const [applying,setApplying] = useState(false);
  const [bakeMode, setBakeMode] = useState("fk");
  const [tool, setTool] = useState<"select"|"rotate"|"ik">("rotate");
  const [editingScope, setEditingScope] = useState("frame");
  const [overlay, setOverlay] = useState(true);
  const [rawReference,setRawReference] = useState(false);
  const [poseRotation, setPoseRotation] = useState<Rotation>();
  const [first, setFirst] = useState(0);
  const [last, setLast] = useState(1);
  const [fade, setFade] = useState(0);
  const [releaseFoot,setReleaseFoot] = useState("");
  const [destination,setDestination]=useState("");
  const [destInfo,setDestInfo]=useState<Inspection>();
  const [destJob,setDestJob]=useState<{base:string;id:string;all:boolean}>();
  const [space, setSpace] = useState<RotationSpace>("local");
  const [chain, setChain] = useState("arm_R");
  const [offset, setOffset] = useState([0, 0, 0]);
  const [pole, setPole] = useState([0, 0, 0]);
  const [bvhUnits, setBvhUnits] = useState(.01);
  const [zUp, setZUp] = useState(false);
  const [curves, setCurves] = useState(false);
  const current = useRef({ host, clock, tab, versions, frame, preview, mapping, selected });
  current.current = { host, clock, tab, versions, frame, preview, mapping, selected };
  const active = versions[revision];
  const writing = applying || !!sessions[host]?.writing_job;
  const sourceDraft = useRef(path);
  sourceDraft.current = path;

  const event = useCallback((type: string, payload: object = {}) => {
    if (!current.current.host) return Promise.resolve();
    return json("/dcc/event", { session: current.current.host, event: type, payload, sender: "desktop" })
      .catch((e: Error) => setError(e.message));
  }, []);

  async function applyLayer() {
    if (!host || !bake || writing || pendingWrite.current) return;
    const pending = {session:host,job:bake};
    pendingWrite.current = pending;
    setApplying(true);
    setPlaying(false);
    setError("");
    setLabel("等待 DCC 应用动画层");
    try {
      await json("/dcc/event", {session:host,event:"apply",payload:{job:bake},sender:"desktop"});
    } catch (error) {
      if (pendingWrite.current === pending) {
        pendingWrite.current = undefined;
        setApplying(false);
      }
      throw error;
    }
  }

  useEffect(() => {
    let stop = false;
    async function listen() {
      let after = 0;
      while (!stop) {
        try {
          const health = await json<{sessions: Record<string, Session>}>("/health");
          if (stop) return;
          setConnection(true);
          setSessions(health.sessions);
          if (pendingWrite.current && !health.sessions[pendingWrite.current.session]) {
            pendingWrite.current = undefined;
            setApplying(false);
          }
          const update = await json<{sequence: number; events: DccEvent[]}>("/events?wait=10&after=" + after);
          after = update.sequence;
          for (const item of update.events) {
            if (stop || item.type !== "dcc" || item.sender === "desktop") continue;
            const p = item.payload || {};
            const pending = pendingWrite.current;
            if (pending && item.session === pending.session &&
                (item.event === "context" || (item.event === "response" && p.action === "apply" &&
                  (p.job === pending.job || (!p.job && p.error))))) {
              pendingWrite.current = undefined;
              setApplying(false);
            }
            if (item.session !== current.current.host) continue;
            if (item.event === "frame" && typeof p.seconds === "number" && current.current.clock?.length) {
              const times = current.current.clock, seconds = p.seconds;
              let lo = 0, hi = times.length - 1;
              while (lo < hi) { const mid = (lo + hi) >> 1; if (times[mid] - times[0] < seconds) lo = mid + 1; else hi = mid; }
              setFrame(lo);
            }
            if (item.event === "selection" && typeof p.joint === "string") {
              const {preview,mapping,tab} = current.current;
              const slot = Object.keys(preview?.bake_plan?.target_slots || {}).find(s => preview?.bake_plan?.target_slots[s] === p.joint);
              if (slot && tab === "mapping") setMappingJoint(Object.keys(mapping).find(n => mapping[n] === slot) || "");
              if (slot && tab === "pose") {
                const joint = preview?.canonical_slots?.[slot] || "";
                if (joint !== current.current.selected) setPoseRotation(undefined);
                setPoseJoint(joint);
              }
            }
            if (item.event === "response") {
              if (p.error) setError(String(p.error));
              else if (p.rig) { setRig(p.rig as RigProfile); setBakeMode("fk"); setLabel("目标绑定已读取"); }
              else setLabel(typeof p.label === "string" ? p.label : "DCC 已完成操作");
            }
            if (item.event === "context") { setRig(undefined); setBake(""); }
          }
        } catch {
          after = 0;
          if (!stop) setConnection(false);
          await new Promise(resolve => setTimeout(resolve, 1200));
        }
      }
    }
    void listen();
    return () => { stop = true; };
  }, []);

  async function run<T>(action: string, inputs: object) {
    setError(""); setBusy(true); setLabel("任务已排队");
    try {
      const { job: id } = await json<{job: string}>("/jobs", { action, inputs });
      setJob(id);
      for (;;) {
        const state = await json<{state: string; label?: string; error?: string}>("/jobs/" + id);
        if (state.label) setLabel(state.label);
        if (state.state === "failed" || state.state === "cancelled") throw new Error(state.error || "任务已取消");
        if (state.state === "done") { setLabel("任务已完成"); return { id, result: await file<T>(id, "result.json") }; }
        await new Promise(resolve => setTimeout(resolve, 330));
      }
    } catch (e) { setError((e as Error).message); return undefined; }
    finally { setBusy(false); setJob(""); }
  }

  async function inspect(input: string, root?: string) {
    if (!input.trim()) return;
    const out = await run<Inspection>("inspect", { source: input.trim(), root, unit_m:bvhUnits, z_up:zUp });
    if (!out) return;
    const value = out.result;
    setInspection(value); setPath(value.source); setTake(value.takes[0]?.name || "");
    setRawReference(false);
    setMapping(value.profile?.mapping || {}); setReferenceRotations(value.profile?.reference_rotations || {});
    setConfirmed(value.profile?.confirmed ?? false); setQuery("");
    setMappingJoint(value.source_skeleton?.names[0] || ""); setPoseJoint(""); setPoseRotation(undefined);
    setTab("mapping"); setTool("rotate");
    setVersions([]); setRevision(-1); setPreview(undefined); setPoseViews([]); setClock(undefined); setFrame(0);
    setRig(undefined); setBake(""); setPlaying(false);
  }

  async function loadPose(id: string, move = true) {
    const info = await file<Preview>(id, "preview.json");
    const views = await Promise.all(Object.entries(info.views).map(async ([kind, skeleton]) => ({
      ...skeleton, kind:kind as ViewKind, samples: await track(id, kind + ".f32"), frames: info.frames, color: COLORS[kind as ViewKind],
      axes: info.axes?.includes(kind) ? await track(id, kind + "-axes.f32") : undefined,
    })));
    const time = new Float64Array(await (await request("/jobs/" + id + "/files/times.f64")).arrayBuffer());
    setPreview(info); setPoseViews(views); setClock(time);
    if (move) { setFrame(0); setFirst(0); setLast(1); setEditingScope("frame"); setPoseJoint(""); setPoseRotation(undefined); }
  }

  const guarded = (action: () => Promise<unknown>) => () => { void action().catch((e: Error) => setError(e.message)); };

  useEffect(() => {
    if (saved && saved.revision >= 0 && saved.versions[saved.revision]) {
      void loadPose(saved.versions[saved.revision]).catch(e => setError(String(e.message)));
    }
  }, [saved]);

  useEffect(() => {
    if (inspection) {
      try { localStorage.setItem(sessionKey,JSON.stringify({inspection,mapping,referenceRotations,confirmed,take,versions,revision})); }
      catch { /* The active workbench remains usable when the WebView storage quota is reached. */ }
    }
  }, [inspection,mapping,referenceRotations,confirmed,take,versions,revision]);

  function selectJoint(name: string) {
    setPlaying(false);
    if (tab === "mapping") setMappingJoint(name);
    else {
      if (name !== poseJoint) setPoseRotation(undefined);
      setPoseJoint(name);
    }
    const slot = tab === "mapping" ? mapping[name] : Object.keys(preview?.canonical_slots || {}).find(s => preview?.canonical_slots?.[s] === name);
    if (slot && preview?.bake_plan?.target_slots[slot]) void event("selection",{joint:preview.bake_plan.target_slots[slot]});
  }

  async function solve() {
    if (!confirmed || !inspection?.profile) return;
    const result = await run("solve", { source: inspection.source, take,
      profile: { ...inspection.profile, mapping, reference_rotations:referenceRotations, confirmed: true } });
    if (!result) return;
    await loadPose(result.id);
    setVersions([result.id]); setRevision(0); setBake(""); setTab("pose");
  }

  async function confirmMapping() {
    if (!inspection?.profile) return;
    const out = await run<Inspection>("profile",{source:inspection.source,root:inspection.root,
      standard_version:inspection.profile.standard_version,unit_m:bvhUnits,z_up:zUp,take:inspection.tpose?.take || take,
      recalibrate:inspection.tpose?.method === "recomputed",confirm_mapping:mapping,reference_rotations:referenceRotations});
    if (out?.result.profile?.confirmed) {
      setInspection(out.result);
      setReferenceRotations(out.result.profile.reference_rotations || {});
      setConfirmed(true);
      setLabel("映射档案已保存");
    }
  }

  async function recalibrate() {
    if (!inspection?.profile || !take) return;
    const out = await run<Inspection>("inspect",{source:inspection.source,root:inspection.root,
      standard_version:inspection.profile.standard_version,unit_m:bvhUnits,z_up:zUp,take,recalibrate:true,suggest_mapping:mapping,reference_rotations:referenceRotations});
    if (!out?.result.tpose) return;
    setInspection(out.result);
    setReferenceRotations(out.result.profile?.reference_rotations || {});
    setConfirmed(false);
    setRawReference(false);
  }

  async function applyEdit() {
    if (!active || !canApply) return;
    const range = editingScope === "frame" ? {first:frame,last:frame+1,fade:0} : {first,last,fade};
    const patch = tool === "ik" ? { ...range, mode:"ik", chain, offset_m:offset, pole_m:pole }
      : { ...range, mode:"fk", joint:selected, rotation_xyzw:poseRotation, space:"local" };
    const result = await run("edit", { base: active, patch:{...patch,release_support:releaseFoot} });
    if (!result) return;
    await loadPose(result.id, false);
    setVersions([...versions.slice(0, revision + 1), result.id]); setRevision(revision + 1); setBake("");
    setPoseRotation(undefined); setOffset([0,0,0]); setPole([0,0,0]);
  }

  async function changeRevision(index: number) {
    const id = versions[index];
    if (!id) return;
    await loadPose(id, false); setRevision(index); setBake(""); setPoseRotation(undefined);
  }

  useEffect(() => {
    if (!playing || !clock?.length) return;
    let token = 0;
    let point = current.current.frame;
    const firstTime = clock[point];
    const started = performance.now();
    function playback(now: number) {
      const time = firstTime + (now - started) / 1000;
      while (point < clock!.length - 1 && clock![point + 1] <= time) point++;
      setFrame(point);
      if (point === clock!.length - 1) setPlaying(false); else token = requestAnimationFrame(playback);
    }
    token = requestAnimationFrame(playback);
    return () => cancelAnimationFrame(token);
  }, [clock, playing]);

  const restViews = useMemo(() => [rawReference && inspection?.native_skeleton || inspection?.source_skeleton,inspection?.canonical_skeleton].flatMap((s,i): SkeletonView[] =>
    s ? [{kind:i===0?"source":"v2",names:s.names,parents:s.parents,samples:new Float32Array(s.positions.flat()),
      axes:s.axes && new Float32Array(s.axes.flat(2)),color:i===0 ? COLORS.source : COLORS.v2,frames:1}] : []), [inspection,rawReference]);
  const sourceRef = restViews.find(v=>v.kind==="source"), v2Ref = restViews.find(v=>v.kind==="v2");
  const poseView = poseViews.find(v=>v.kind==="v2");
  const mappingPage = tab === "mapping";
  const awaitingRoot = mappingPage && inspection?.requires_root;
  const pickKind = mappingPage ? "source" : "v2";
  const baseView = mappingPage ? sourceRef : poseView;
  const jointIndex = baseView?.names.indexOf(selected) ?? -1;
  const baseLocal = baseView?.axes && jointIndex >= 0 ? localTransform(baseView,mappingPage?0:frame,jointIndex) : undefined;
  const previewReference = preview?.v2_reference_local_xyzw?.[jointIndex];
  const referenceIndex = v2Ref?.names.indexOf(selected) ?? -1;
  const neutral = mappingPage ? baseLocal?.rotation.clone() : previewReference ? new Quaternion(...previewReference)
    : v2Ref?.axes && referenceIndex >= 0 ? localTransform(v2Ref,0,referenceIndex).rotation : undefined;
  const rotation = mappingPage ? referenceRotations[selected] : poseRotation;
  const channelRotation = baseLocal && neutral ? xyzDegrees(neutral.clone().invert().multiply(baseLocal.rotation)
    .multiply(rotation ? new Quaternion(...rotation) : new Quaternion()).normalize()) : undefined;
  const mappingViews = useMemo(() => sourceRef && v2Ref ? [
    displayReference(sourceRef,v2Ref,rawReference ? sourceRef : applyLocalRotations(sourceRef,0,referenceRotations),
      Object.keys(mapping).find(n=>mapping[n]==="Hips"),inspection?.tpose?.scale),v2Ref,
  ] : restViews, [sourceRef,v2Ref,referenceRotations,mapping,restViews,rawReference,inspection?.tpose?.scale]);
  const visiblePose = useMemo(() => poseRotation && tool !== "ik" ? poseViews.map(view => view.kind !== "v2" ? view
    : applyLocalRotations(view,frame,{[poseJoint]:poseRotation})) : poseViews, [poseRotation,poseViews,poseJoint,frame,tool]);
  const shownViews = (mappingPage ? mappingViews : visiblePose).filter(view => overlay || view.kind === pickKind);
  const nodes = tab === "mapping" ? inspection?.source_skeleton?.names || [] : preview?.views.v2.names || [];
  const visibleNodes = nodes.filter(name => name.toLowerCase().includes(query.toLowerCase())
    || (mapping[name] || "").toLowerCase().includes(query.toLowerCase()));
  const duration = clock?.length ? clock[clock.length - 1] - clock[0] : 0;
  const seconds = clock?.length ? clock[frame] - clock[0] : 0;
  const chainNames = useMemo(() => {
    const side = chain.endsWith("L") ? "l" : "r";
    return (chain.startsWith("arm") ? ["upper_arm","forearm","wrist"] : ["thigh","shin","ankle"]).map(n => n+"_"+side);
  }, [chain]);
  const tree = tab === "mapping" ? inspection?.source_skeleton : preview?.views.v2;
  const candidates = Object.entries(inspection?.diagnostics?.chains || {}).filter(([,rows]) => rows.some(v => v.nodes.includes(selected)));
  const editable = nodes.filter(n => n !== "motion_root" && !!preview?.canonical_slots &&
    Object.values(preview.canonical_slots).includes(n) && !preview?.held?.includes(n));
  const canRotate = !!baseLocal && !busy && !playing && (mappingPage ? !rawReference : editable.includes(selected));
  const canMove = !mappingPage && !busy && !playing && chainNames.every(n => editable.includes(n));
  const canApply = !busy && !!active && (tool === "ik" ? canMove && [...offset,...pole].some(v=>v!==0) : canRotate && !!poseRotation);

  function rotateLocal(desired: Quaternion) {
    if (!canRotate || !baseLocal) return;
    const delta = baseLocal.rotation.clone().invert().multiply(desired).normalize();
    const value = delta.angleTo(new Quaternion()) < 1.e-7 ? undefined : delta.toArray() as Rotation;
    if (mappingPage) {
      setReferenceRotations(previous => {
        const next = {...previous};
        if (value) next[selected] = value; else delete next[selected];
        return next;
      });
      setConfirmed(false);
    } else setPoseRotation(value);
  }

  function clearRotation() {
    if (mappingPage && referenceRotations[selected] && baseLocal) rotateLocal(baseLocal.rotation);
    if (!mappingPage) setPoseRotation(undefined);
  }

  function changeTab(next: string) {
    setQuery(""); setTab(next); setPlaying(false);
    if (next === "mapping" && tool === "ik") setTool("rotate");
  }

  function mirrorMapping() {
    const mapped = mapping[selected];
    if (!mapped || !/_[LR]$/.test(mapped)) return;
    const left = mapped.endsWith("_L");
    const side = left ? "L" : "R";
    const other = left ? "R" : "L";
    const matches = [selected.replace(new RegExp("(^|[_. :]|032)"+side+"(?=$|[_. :]|FBXASC)","i"),"$1"+other),
      selected.replace(new RegExp(left ? "left" : "right","i"),left ? "Right" : "Left")];
    const counterpart = nodes.find(n => n !== selected && matches.some(s => s.toLowerCase()===n.toLowerCase()));
    if (!counterpart) { setError("没有找到相反侧节点"); return; }
    const slot = mapped.slice(0,-1)+other;
    const revised = Object.fromEntries(Object.entries(mapping).filter(([,n])=>n!==slot));
    revised[counterpart] = slot; setMapping(revised); setConfirmed(false); selectJoint(counterpart);
  }

  function rootSelect() {
    if (!inspection) return null;
    return <select aria-label="源骨架分支" value={inspection.root || ""} disabled={busy}
      onChange={e=>void inspect(inspection.source,e.target.value)}>
      <option value="" disabled>选择根节点</option>
      {inspection.roots.map(root=>{
        const count = inspection.root_candidates?.find(row=>row.name===root)?.joints;
        return <option key={root} value={root}>{root}{count === undefined ? "" : ` · ${count} 个关节`}</option>;
      })}
    </select>;
  }

  return <main className="workbench">
    <header className="toolbar">
      <div className="brand"><span className="brand-mark"><Workflow size={20} /></span><div>Motion Bridge<small>动作工作台</small></div></div>
      <label className="file-box"><FolderOpen size={16} /><input aria-label="源动画路径" placeholder="选择 FBX、GLB、glTF 或 BVH"
        value={path} onChange={e => setPath(e.target.value)} onKeyDown={e => { if (e.key === "Enter") void inspect(path); }} /></label>
      <button className="button" disabled={busy} onClick={guarded(async () => {
        const selectedPath = await pickSource(); if (selectedPath) await inspect(selectedPath);
        else if (!isTauri() && sourceDraft.current) await inspect(sourceDraft.current);
      })}>打开动画</button>
      <button className="button quiet" disabled={!connection || busy} onClick={guarded(async () => {
        const demo = await json<{source: string | null}>("/demo"); if (demo.source) await inspect(demo.source);
        else setError("此安装中没有 run_stop 样例");
      })}>加载样例</button>
      <span className="service-status"><i className={connection ? "online" : ""} />{connection ? "本地服务已连接" : "连接中"}</span>
    </header>
    <nav className="tabs">
      <button className={tab === "mapping" ? "active" : ""} onClick={() => changeTab("mapping")}><GitBranch size={15} /> 骨架映射</button>
      <button className={tab === "pose" ? "active" : ""} onClick={() => changeTab("pose")}><SlidersHorizontal size={15} /> 姿势修正</button>
      <button className={tab==="standard"?"active":""} onClick={()=>changeTab("standard")}><Bone size={15}/> 标准骨架审定</button>
      {isTauri() && tab!=="standard" && <button className="detach" onClick={guarded(() => showWindow(tab))}>独立窗口</button>}
      <span className="toolbar-spacer" />
      <label className="session-picker"><Link2 size={14} /><select aria-label="DCC 会话" value={host} onChange={e => {setHost(e.target.value); setRig(undefined); setBake("");}}>
        <option value="">独立工作台</option>{Object.entries(sessions).map(([key, value]) => <option key={key} value={key}>{value.host} · {leaf(value.scene)}</option>)}
      </select></label>
    </nav>
    {tab==="standard" ? <StandardEditor run={run} busy={busy} error={setError} source={inspection?.source_skeleton}/> : <section className="workspace">
      <aside className="panel left">
        <div className="panel-title"><Bone size={16} /><h2>{tab === "mapping" ? "源骨架" : "V2 关节"}</h2><span>{nodes.length || "—"}</span></div>
        <input className="search" aria-label="搜索关节" placeholder="搜索关节或语义槽位" value={query} onChange={e => setQuery(e.target.value)} />
        <div className="joint-list">
          {visibleNodes.map((name) => <button key={name} className={name === selected ? "joint selected" : "joint"} title={name}
            onClick={() => selectJoint(name)} style={{paddingLeft:8+8*depth(tree,name)}}>
            <i className={mapping[name] ? "mapped" : ""} /><span>{name}</span>{tab === "mapping" && mapping[name] && <small>{mapping[name]}</small>}
          </button>)}
          {!visibleNodes.length && <p className="muted empty-list">{nodes.length ? "没有匹配的关节" :
            awaitingRoot ? "选择源骨架后显示关节" : "载入动作后显示骨架"}</p>}
        </div>
        {tab === "mapping" && inspection?.takes.length ? <div className="panel-footer"><label>Take<select value={take} onChange={e => setTake(e.target.value)}>{inspection.takes.map(t => <option key={t.name}>{t.name}</option>)}</select></label></div> : null}
        {mappingPage && inspection?.source.toLowerCase().endsWith(".fbx") && <div className="panel-footer">
          <label>参考蒙皮 FBX（可选）
            <input placeholder="同绑定的带网格角色" value={skinReference} title={skinReference}
              onChange={e=>setSkinReference(e.target.value)}/>
          </label>
          {isTauri() && <button className="button quiet" disabled={busy} onClick={guarded(async()=>{
            const selected=await pickSource();
            if (selected) setSkinReference(selected);
          })}><FolderOpen size={14}/>选择参考蒙皮</button>}
          {skinReference && <button onClick={()=>setSkinReference("")}>清除</button>}
          <label><input type="checkbox" checked={repairGround} onChange={e=>setRepairGround(e.target.checked)}/>已确认水平支撑面</label>
          {repairGround && <label>地面 Y（米）<input type="number" step="any" value={groundHeight} onChange={e=>setGroundHeight(e.target.value)}/></label>}
          <label><input type="checkbox" checked={repairScale} onChange={e=>setRepairScale(e.target.checked)}/>已核对角色尺寸</label>
          <label><input type="checkbox" checked={allowSliding} onChange={e=>setAllowSliding(e.target.checked)}/>动作含主动滑行</label>
          {skinReference.trim() && repairGround && Number(groundHeight)===0 && !allowSliding &&
            <label title="单层、单 Take、纯骨架 FBX。按 Biped 父链识别骨骼并读取参考鞋底。">
              <input type="checkbox" checked={stableBiped} onChange={e=>setStableBiped(e.target.checked)}/>Biped 单脚支撑校准
            </label>}
          <button className="button" disabled={busy || !take || (!confirmed && !useStable) || (repairGround && !groundHeight.trim())} onClick={guarded(async()=>{
            setRepairResult(undefined);
            if (skinReference.trim() && !/\.fbx$/i.test(skinReference.trim())) throw new Error("参考蒙皮需要 FBX 文件");
            const out=await run<{decision:string;reason?:string}>("native_repair",{source:inspection.source,take,
              reference:skinReference.trim() || undefined,
              stable_biped:useStable,profile:useStable?undefined:{...inspection.profile,mapping,confirmed},ground_y_m:repairGround?Number(groundHeight):null,
              scale_confirmed:repairScale,allow_sliding:allowSliding});
            if(out){
              setRepairResult({id:out.id,save:out.result.decision!=="review",source:inspection.source,take});
              setLabel(out.result.reason || "已完成原骨架修复与 FBX 回读");
            }
          })}>修复源骨架动画</button>
          {repairResult?.source===inspection.source && repairResult.take===take && <>
            {repairResult.save && <button onClick={guarded(()=>exportFile(repairResult.id,"repaired"))}>保存源骨架 FBX</button>}
            {isTauri() && <button onClick={guarded(()=>openJobFolder(repairResult.id))}>打开修复报告目录</button>}
          </>}
        </div>}
      </aside>
      <section className="stage">
        <div className="stage-head"><div><h1>{path ? leaf(path) : "动作预览"}</h1><p>{tab === "mapping" ? "参考姿态 · 骨架映射" : preview ? preview.take + " · " + preview.fps + " fps" : "求解完成后查看动画"}</p></div>
          <div className="legend"><span><i className="source-dot" />源骨架</span><span><i className="v2-dot" />统一骨架</span>{shownViews.length > 2 && <span><i className="target-dot" />目标</span>}</div>
        </div>
        <div className="view-toolbar" role="group" aria-label="视图工具">
          <button aria-pressed={tool==="select"} onClick={()=>setTool("select")}>选择 <kbd>Q</kbd></button>
          <button aria-pressed={tool==="rotate"} onClick={()=>setTool("rotate")}>旋转 <kbd>E</kbd></button>
          {!mappingPage && <button aria-pressed={tool==="ik"} onClick={()=>setTool("ik")}>IK 移动 <kbd>W</kbd></button>}
          <label className="view-space">旋转空间<select aria-label="旋转空间" value={space} disabled={tool!=="rotate"} onChange={e=>setSpace(e.target.value as RotationSpace)}>
            <option value="local">本地</option><option value="parent">父级</option><option value="world">世界</option>
          </select></label>
          <span className="toolbar-spacer" />
          {mappingPage && inspection?.tpose && <button aria-pressed={rawReference} onClick={()=>setRawReference(!rawReference)}>
            {rawReference ? "原始姿势" : "校准 T-pose"}
          </button>}
          <button aria-pressed={overlay} onClick={()=>setOverlay(!overlay)}>叠加对照</button>
        </div>
        <div className="viewport">
          <Viewport views={shownViews} frame={mappingPage ? 0 : frame} picked={selected} pickKind={pickKind}
            sceneKey={mappingPage ? sourceRef && `mapping:${inspection?.profile?.fingerprint}` || "" : preview && `pose:${preview.source}:${preview.take}` || ""}
            onPick={selectJoint} onTool={setTool} tool={tool} chain={mappingPage ? undefined : chainNames}
            space={space} canRotate={canRotate} canMove={canMove} onRotate={rotateLocal}
            onTranslate={delta=>setOffset(previous=>previous.map((value,i)=>+(value+delta[i]).toFixed(5)))}
            onManipulate={()=>setPlaying(false)} onClear={()=>{clearRotation();setOffset([0,0,0]);setPole([0,0,0]);}} />
          {!shownViews.length && (awaitingRoot
            ? <div className="empty-view root-picker"><Spline size={34} /><h2>选择源骨架</h2>
                <p>此文件包含多个骨架分支。请选择要预览和重定向的角色。</p>{rootSelect()}</div>
            : <div className="empty-view"><Spline size={34} /><h2>{mappingPage ? "打开源动画" : "等待重定向结果"}</h2>
                <p>{mappingPage ? "支持 FBX 骨架与动画 take" : "在骨架映射窗口确认映射后运行求解"}</p></div>)}
          <span className="view-help">Alt + 左键环绕 · 中键平移 · 右键推拉　|　F 聚焦选中 · A 查看全部</span>
        </div>
        <section className="timeline">
          <div className="playback">
            <button className="icon" aria-label={playing ? "暂停" : "播放"} disabled={!preview} onClick={() => {if (!playing && frame === preview!.frames - 1) setFrame(0); setPlaying(!playing);}}>{playing ? <Pause size={18} /> : <Play size={18} />}</button>
            <code>{String(frame).padStart(4, "0")} / {String(Math.max(0, (preview?.frames || 1) - 1)).padStart(4, "0")}</code>
            <span>{seconds.toFixed(2)} s / {duration.toFixed(2)} s</span>
            <div className="toolbar-spacer" />
            {tab === "pose" && <button className="button quiet" disabled={!preview} onClick={() => setCurves(!curves)}>关节曲线</button>}
            <button className="icon" disabled={busy || revision < 1} aria-label="上一版本" onClick={guarded(() => changeRevision(revision - 1))}><ArrowLeft size={17} /></button>
            <button className="icon" disabled={busy || revision + 1 >= versions.length} aria-label="下一版本" onClick={guarded(() => changeRevision(revision + 1))}><ArrowRight size={17} /></button>
          </div>
          <input aria-label="播放帧" type="range" disabled={!preview} min="0" max={Math.max(1,(preview?.frames || 1)-1)} value={frame}
            onChange={e => {const f = Number(e.target.value); setFrame(f); setPlaying(false); if (clock) void event("frame",{seconds:clock[f]-clock[0]});}} />
          {tab === "pose" && curves && <MotionCurve data={poseViews[1]} clock={clock} joint={selected} frame={frame} />}
        </section>
      </section>
      <aside className="panel right">
        <div className="panel-title"><Crosshair size={16} /><h2>{tab === "mapping" ? "骨架映射与通道" : "姿势编辑与通道"}</h2></div>
        <div className="inspector">
          <ChannelBox joint={selected} position={baseLocal?.position.toArray()} angles={mappingPage && rawReference ? undefined : channelRotation}
            editable={canRotate && !!neutral && tool!=="ik"} changed={!!rotation}
            onChange={(axis,value)=>{
              if (!neutral || !channelRotation) return;
              const values = channelRotation.map((x,i)=>i===axis ? value : x);
              rotateLocal(neutral.clone().multiply(xyzRotation(values)));
            }} onReset={clearRotation} />
          {tab === "mapping" ? <>
            {/\.bvh$/i.test(path) && <div className="fields"><label>BVH 单位（米）<input type="number" min="0.001" step="0.001" value={bvhUnits} onChange={e => setBvhUnits(Number(e.target.value))} /></label>
              <label>BVH 上轴<select value={zUp ? "Z" : "Y"} onChange={e => setZUp(e.target.value==="Z")}><option>Y</option><option>Z</option></select></label></div>}
            {inspection && !inspection.requires_root && inspection.roots.length>1 && <label>
              {inspection.root_selection === "unique_humanoid_branch" ? "自动选择的源骨架" : "源骨架分支"}
              {rootSelect()}
            </label>}
            <dl><dt>骨架家族</dt><dd>{inspection?.diagnostics?.family || "—"}</dd><dt>已映射</dt><dd>{Object.keys(mapping).length} 个槽位</dd></dl>
            {inspection?.tpose && <section className="tpose-check">
              <h3>T-pose 对位</h3>
              <p className="note" title={inspection.tpose.source}>{inspection.tpose.method.startsWith("confirmed_") ? "复用已确认档案" : inspection.tpose.sample_count===1 ? "静态参考" : "整段动作分析"} · {inspection.tpose.take} · {inspection.tpose.sample_count} 帧</p>
              <table aria-label="掌足 T-pose 差异">
                <thead><tr><th>槽位</th><th>位置差 (cm)</th><th>方向差 (°)</th></tr></thead>
                <tbody>{(["Foot_L","Foot_R","Hand_L","Hand_R"] as const).map(slot=>{
                  const row = inspection.tpose!.joints[slot];
                  const source = Object.keys(mapping).find(n=>mapping[n]===slot);
                  const current = row && row.source === source;
                  return <tr key={slot} className={selected===source && source ? "selected" : undefined}>
                    <th><button disabled={!source} onClick={()=>selectJoint(source!)}>{slot}</button></th>
                    <td>{current ? `${(100*row.native_offset_m).toFixed(1)} → ${(100*row.calibrated_offset_m).toFixed(1)}` : "—"}</td>
                    <td>{current && row.native_axis_deg !== undefined && row.calibrated_axis_deg !== undefined
                      ? `${row.native_axis_deg.toFixed(1)} → ${row.calibrated_axis_deg.toFixed(1)}` : "—"}</td>
                  </tr>;
                })}</tbody>
              </table>
              {mapping[selected] && inspection.canonical_mapping?.[mapping[selected]] && <p className="note">
                统一骨架 {inspection.canonical_mapping[mapping[selected]]}
                {inspection.tpose.terminals[mapping[selected]]?.stance_samples !== undefined
                  && ` · ${inspection.tpose.terminals[mapping[selected]].stance_samples} 个落脚证据样本`}
              </p>}
              <button className="button full" disabled={busy || !take || !Object.values(mapping).includes("Hips")}
                onClick={guarded(recalibrate)}>按当前 Take 重新校准</button>
            </section>}
            <label>语义槽位<select aria-label="语义槽位" disabled={busy || !selected || !nodes.includes(selected)} value={mapping[selected] || ""}
              onChange={e => {
                const copy = { ...mapping }, choice = e.target.value;
                if (choice) { for (const n of Object.keys(copy)) if (copy[n] === choice) delete copy[n]; copy[selected] = choice; }
                else delete copy[selected];
                setMapping(copy); setConfirmed(false);
              }}><option value="">留空</option>{[...new Set([...(inspection?.slots || []), ...(mapping[selected] ? [mapping[selected]] : [])])].map(s => <option key={s}>{s}</option>)}</select></label>
            {mapping[selected] && inspection?.diagnostics?.sources?.[mapping[selected]] && <p className="note">建议依据 · {inspection.diagnostics.sources[mapping[selected]]}</p>}
            {candidates.map(([chain,rows]) => <details key={chain}><summary>{chain} 候选链</summary><ol>{rows.slice(0,3).map((r,i) =>
              <li key={i}>{r.nodes.map(leaf).join(" → ")} <small>{r.score.toFixed(3)}</small></li>)}</ol></details>)}
            {inspection?.diagnostics?.error && <p className="note">{inspection.diagnostics.error}</p>}
            {mapping[selected] && /_[LR]$/.test(mapping[selected]) && <button className="button full" onClick={mirrorMapping}>镜像填充</button>}
            {baseLocal && <p className="note">旋转用于源参考姿势。确认映射后，旋转随档案保存并参与求解。</p>}
            <button className="button full" disabled={busy || !Object.values(mapping).includes("Hips")} onClick={guarded(confirmMapping)}><Check size={16} />{confirmed ? "映射已确认" : "确认当前映射"}</button>
            <button className="button primary full" disabled={busy || !confirmed || !take} onClick={guarded(solve)}><ScanLine size={16} />求解并校验</button>
          </> : <>
            <label>接触修订<select value={releaseFoot} onChange={e=>setReleaseFoot(e.target.value)}><option value="">沿用支撑</option><option value="L">区间内解除左脚支撑</option><option value="R">区间内解除右脚支撑</option></select></label>
            <label>应用范围<select value={editingScope} onChange={e=>{
              setEditingScope(e.target.value);
              if (e.target.value==="range") {setFirst(frame);setLast(frame+1);}
            }}><option value="frame">当前帧 · {frame}</option><option value="range">指定帧段</option></select></label>
            {editingScope === "range" && <>
              <div className="fields"><label>起帧<input type="number" min="0" value={first} onChange={e => setFirst(Number(e.target.value))} /></label><label>结束帧（不含）<input type="number" min="1" value={last} onChange={e => setLast(Number(e.target.value))} /></label></div>
              <label>过渡帧<input type="number" min="0" value={fade} onChange={e => setFade(Number(e.target.value))} /></label>
              <p className="note">视图显示完整改动。提交时，帧段两端按过渡帧数衰减。</p>
            </>}
            {tool !== "ik" ? <>
              <label>关节<select aria-label="关节" value={selected} onChange={e => selectJoint(e.target.value)}><option value="">选择骨骼</option>{nodes.map(n => <option key={n}>{n}</option>)}</select></label>
              {selected && !editable.includes(selected) && <p className="note">该节点由参考姿势或根骨锁定，通道只读。</p>}
            </> : <>
              <label>肢体链<select value={chain} onChange={e => {setChain(e.target.value);setOffset([0,0,0]);setPole([0,0,0]);}}>{Object.entries({arm_L:"左臂",arm_R:"右臂",leg_L:"左腿",leg_R:"右腿"}).map(([id,title]) => <option key={id} value={id}>{title}</option>)}</select></label>
              {[[offset,setOffset,"末端偏移（米）"],[pole,setPole,"极向量偏移（米）"]].map(([values,update,title]) => <fieldset key={title as string}><legend>{title as string}</legend><div className="fields three">{degrees.map((d,i) => <label key={d}>{d}<input type="number" step=".01" value={(values as number[])[i]} onChange={e => (update as (v: number[]) => void)((values as number[]).map((x,j) => i === j ? Number(e.target.value) : x))} /></label>)}</div></fieldset>)}
            </>}
            <button className="button primary full" disabled={!canApply} onClick={guarded(applyEdit)}>提交姿势修正</button>
            <div className="fields">
              <button className="button" disabled={!active} onClick={guarded(() => exportFile(active!, "m"))}><ArrowDownToLine size={14} />米制 FBX</button>
              <button className="button" disabled={!active} onClick={guarded(() => exportFile(active!, "cm"))}><ArrowDownToLine size={14} />厘米制 FBX</button>
            </div>
            {active && isTauri() && <button className="button quiet full" onClick={guarded(() => openJobFolder(active))}>打开产物目录</button>}
            <details><summary>重定向到目标 FBX 骨架</summary>
              <label>目标绑定文件<input value={destination} placeholder="目标 FBX 路径" onChange={e=>{setDestination(e.target.value);setDestInfo(undefined);setDestJob(undefined);}}/></label>
              <button disabled={busy||!active} onClick={guarded(async()=>{
                const source=destination.trim()||await pickSource();if(!source)return;
                setDestination(source);setDestJob(undefined);
                const result=await run<Inspection>("inspect",{source,standard_version:inspection?.profile?.standard_version});
                setDestInfo(result?.result);
              })}>读取目标映射</button>
              {destInfo?.requires_root&&<select aria-label="目标骨架分支" value="" onChange={async e=>{const out=await run<Inspection>("inspect",{source:destination,root:e.target.value,standard_version:inspection?.profile?.standard_version});setDestInfo(out?.result);}}><option value="">选择目标分支</option>{destInfo.roots.map(n=><option key={n}>{n}</option>)}</select>}
              {destInfo?.profile&&<><details><summary>核对目标槽位（{Object.keys(destInfo.profile.mapping).length}）</summary>
                {destInfo.slots?.map(s=><label key={s}>{s}<select value={Object.keys(destInfo.profile!.mapping).find(n=>destInfo.profile!.mapping[n]===s)||""} onChange={e=>{
                  const m=Object.fromEntries(Object.entries(destInfo.profile!.mapping).filter(([n,slot])=>slot!==s&&n!==e.target.value));
                  if(e.target.value)m[e.target.value]=s;setDestJob(undefined);setDestInfo({...destInfo,profile:{...destInfo.profile!,mapping:m,confirmed:false}});
                }}><option value="">缺失</option>{destInfo.source_skeleton?.names.map(n=><option key={n}>{n}</option>)}</select></label>)}</details>
                <button disabled={busy||!active||!Object.values(destInfo.profile.mapping).includes("Hips")} onClick={guarded(async()=>{
                  const p=await run<Inspection>("profile",{source:destination,root:destInfo.root,confirm_mapping:destInfo.profile!.mapping,standard_version:destInfo.profile!.standard_version});
                  if(!p?.result.profile)return;
                  const out=await run<{all_takes_file:string|null}>("target_fbx",{base:active,source:destination,profile:p.result.profile});
                  if(out)setDestJob({base:active,id:out.id,all:!!out.result.all_takes_file});
                })}>确认目标映射并生成动画</button></>}
              {destJob?.base===active&&destJob&&<button onClick={guarded(()=>exportFile(destJob.id,"target"))}>保存目标 FBX</button>}
              {destJob?.base===active&&destJob?.all&&<button onClick={guarded(()=>exportFile(destJob.id,"target_all"))}>保存含原有 takes 的副本</button>}
            </details>
          </>}
          {host && <>
            <div className="separator" />
            <button className="button full" disabled={writing} onClick={guarded(() => event("capture"))}>读取目标绑定</button>
            {rig && <label>控制模式<select value={bakeMode} onChange={e => {setBakeMode(e.target.value); setBake("");}}>
              {(rig.contract?.modes || ["fk","ik","switch"]).map(m => <option key={m} value={m}>{m === "switch" ? "FK → IK → FK" : m.toUpperCase()}</option>)}
            </select></label>}
            {rig && <button className="button" disabled={busy || writing || !active} onClick={guarded(async () => {
              const out = await run("target",{base:active, rig, mode:bakeMode});
              if (out) { setBake(out.id); await loadPose(out.id,false); setTab("pose"); }
            })}>生成控制器计划</button>}
            {bake && <button className="button primary full" disabled={writing} onClick={guarded(applyLayer)}>
              {writing ? "正在应用动画层…" : "应用动画层"}
            </button>}
            {bake && <button className="button quiet full" disabled={writing} onClick={guarded(() => event("verify"))}>回读变形骨骼</button>}
            {bake && isTauri() && <button className="button quiet full" onClick={guarded(() => openJobFolder(bake))}>打开控制器计划目录</button>}
            <button className="button quiet full" disabled={writing} onClick={guarded(() => event("undo"))}>撤销本次写回</button>
          </>}
        </div>
      </aside>
    </section>}
    <footer className={error ? "status error" : "status"}>
      {busy || writing ? <LoaderCircle className="spinner" size={15} /> : <i />}
      <span role="status">{error || label}</span><div className="toolbar-spacer" />
      {job && <button className="button quiet" onClick={guarded(() => json("/jobs/" + job + "/cancel", {}))}>取消任务</button>}
      <span className="footer-detail">V2 · 米制求解</span><ChevronDown size={13} />
    </footer>
  </main>;
}

function ChannelBox({joint,position,angles,editable,changed,onChange,onReset}: {
  joint: string; position?: number[]; angles?: number[]; editable: boolean; changed: boolean;
  onChange: (axis:number,value:number)=>void; onReset: ()=>void;
}) {
  return <section className="channel-box" aria-label="通道栏">
    <div className="channel-title"><strong>通道栏</strong>{changed && <span>已调整</span>}</div>
    <div className="selected-name" title={joint}>{joint || "未选中关节"}</div>
    {position && <div className="channel-grid">
      <div className="channel-heading">平移 · 父级局部 / 米</div>
      {degrees.map((axis,i)=><label className="channel-row" key={"t"+axis}><span>平移 {axis}</span>
        <input aria-label={"平移 "+axis} readOnly value={position[i].toFixed(4)} />
      </label>)}
      {angles && <>
        <div className="channel-heading">旋转 · 相对参考 XYZ / °</div>
        {degrees.map((axis,i)=><RotationInput key={joint+axis} axis={axis} value={angles[i]} editable={editable}
          onCommit={value=>onChange(i,value)} />)}
      </>}
    </div>}
    {changed && <button className="button quiet full" disabled={!editable} onClick={onReset}>清除此关节的调整</button>}
  </section>;
}

function RotationInput({axis,value,editable,onCommit}: {
  axis: string; value: number; editable: boolean; onCommit:(value:number)=>void;
}) {
  const [draft,setDraft] = useState<string>();
  const cancel = useRef(false);
  const displayed = Math.abs(value)<.0005 ? "0.000" : value.toFixed(3);
  return <label className="channel-row"><span>旋转 {axis}</span><input type="text" inputMode="decimal"
    aria-label={"旋转 "+axis} readOnly={!editable} value={draft ?? displayed}
    onFocus={e=>{cancel.current=false; if (editable) e.currentTarget.select();}}
    onChange={e=>setDraft(e.target.value)}
    onBlur={()=>{
      if (!cancel.current && editable && draft?.trim() && Number.isFinite(Number(draft))) onCommit(Number(draft));
      setDraft(undefined);
    }}
    onKeyDown={e=>{
      if (e.key === "Escape") cancel.current = true;
      if (e.key === "Enter" || e.key === "Escape") {e.preventDefault(); e.currentTarget.blur();}
    }} /></label>;
}

function depth(skeleton: Skeleton | undefined, name: string) {
  if (!skeleton) return 0;
  let i = skeleton.names.indexOf(name), value = 0;
  while (i >= 0 && skeleton.parents[i] >= 0 && value < 6) {
    i = skeleton.parents[i]; value++;
  }
  return value;
}

function MotionCurve({data,clock,joint,frame}: {data?: SkeletonView;clock?: Float64Array;joint: string;frame: number}) {
  const lines = useMemo(() => {
    if (!data || !clock || clock.length<2) return [];
    const i = data.names.indexOf(joint);
    if (i<0) return [];
    const step = Math.max(1,Math.ceil(data.frames/600));
    const t = clock[clock.length-1]-clock[0];
    const indices = Array.from({length:Math.ceil(data.frames/step)},(_,k)=>k*step);
    const values = degrees.map((_,axis)=>indices.map(f=>data.samples[(f*data.names.length+i)*3+axis]));
    const low = Math.min(...values.flat()),height = Math.max(1e-6,Math.max(...values.flat())-low);
    return values.map(v=>v.map((y,k)=>((clock[indices[k]]-clock[0])*380/t).toFixed(2)+","+(66-(y-low)*59/height).toFixed(2)).join(" "));
  },[data,clock,joint]);
  if (!lines.length || !clock) return <p className="note">选择关节以查看三轴轨迹</p>;
  const x = (clock[frame]-clock[0])*380/(clock[clock.length-1]-clock[0]);
  return <svg className="curve" viewBox="0 0 380 71" preserveAspectRatio="none" aria-label="关节世界坐标轨迹">
    {lines.map((line,i)=><polyline key={i} points={line} stroke={["#ff766e","#67d9ab","#65b8ff"][i]} />)}
    <line x1={x} x2={x} y1="0" y2="70" stroke="#dbedff" />
  </svg>;
}

createRoot(document.getElementById("root")!).render(<App />);
