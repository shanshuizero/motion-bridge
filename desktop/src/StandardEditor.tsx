import {useEffect,useMemo,useRef,useState} from "react";
import {Matrix4,Quaternion} from "three";
import {Viewport} from "./Viewport";
import {pickSource,exportFile} from "./api";
import {orientation, type SkeletonView} from "./rigView";

type Joint={parent:string|null;reference_position_m:number[];reference_axes:number[][];fbx_name?:string;[key:string]:any};
type Spec={joints:Record<string,Joint>;[group:string]:any};
type Delta={group:string;id:string;before:any;after:any};
type Result={spec:Spec;base_version:string;default_standard:string;history:string[][];version:string;changes:Delta[];pending:Record<string,string[]>;
  checks:Record<string,{joints:number;marker_matrix_error:number}>; motion?:number[][][]};
type Source={names:string[];parents:number[];positions:number[][]};
type Props={run:<T>(action:string,inputs:object)=>Promise<{id:string;result:T}|undefined>;busy:boolean;
  error:(message:string)=>void;source?:Source};
const groups:Record<string,string>={joints:"实体关节",markers:"定位标记",chains:"关节链",controls:"IK / FK 控件",proxy_meshes:"代理网格",ik_planes:"IK 平面",semantic_slots:"语义槽位"};
const identity=[[1,0,0],[0,1,0],[0,0,1]];
const same=(a:any,b:any)=>JSON.stringify(a)===JSON.stringify(b);
const mul=(a:number[][],v:number[])=>a.map(row=>row.reduce((s,x,i)=>s+x*v[i],0));
const matrixProduct=(a:number[][],b:number[][])=>a.map(row=>b[0].map((_,j)=>row.reduce((s,x,i)=>s+x*b[i][j],0)));
function axes(q:Quaternion){const a=new Matrix4().makeRotationFromQuaternion(q).elements;return [[a[0],a[4],a[8]],[a[1],a[5],a[9]],[a[2],a[6],a[10]]];}
function rigView(spec:Spec,kind:"v2"|"target",marks:boolean,guides:boolean):SkeletonView{
  const names=Object.keys(spec.joints),p=names.map(n=>spec.joints[n].reference_position_m),r=names.map(n=>spec.joints[n].reference_axes);
  const parents=names.map(n=>names.indexOf(spec.joints[n].parent||""));
  const xyz:Record<string,number[]>=Object.fromEntries(names.map((n,i)=>[n,p[i]]));
  for(const [key,m] of Object.entries<any>(spec.markers)){
    const j=spec.joints[m.parent]; if(!j) continue;
    xyz[key]=mul(j.reference_axes,m.local_position_m).map((x,i)=>x+j.reference_position_m[i]);
    if(marks){parents.push(names.indexOf(m.parent));names.push(key);p.push(xyz[key]);r.push(matrixProduct(j.reference_axes,m.local_axes));}
  }
  if(guides)for(const [key,c] of Object.entries<any>(spec.controls)){
    const start=xyz[c.drives]; if(!start)continue;
    parents.push(names.indexOf(c.drives)); names.push(key);r.push(identity);
    p.push(start.map((x,i)=>x+(c.reference_direction_world?.[i]||0)*(c.display_distance_m||0)));
  }
  return {names,parents,kind,frames:1,color:kind==="v2"?0x73aaf8:0x80b6a2,samples:new Float32Array(p.flat()),axes:new Float32Array(r.flat(2))};
}
export function StandardEditor({run,busy,error,source}:Props){
  const [base,setBase]=useState<Result>(),[spec,setSpec]=useState<Spec>(),[id,select]=useState("pelvis"),[group,groupBy]=useState("joints");
  const [review,setReview]=useState<{id:string;result:Result}>(),[reviewer,sign]=useState(""),[version,setVersion]=useState("builtin");
  const [pending,setPending]=useState<Record<string,string[]>>({}),[choices,choose]=useState<Record<string,string>>({});
  const [changes,setChanges]=useState<Delta[]>([]),[path,setPath]=useState(""),[newId,setNewId]=useState("");
  const [past,setPast]=useState<Spec[]>([]),[future,setFuture]=useState<Spec[]>([]),[raw,setRaw]=useState("");
  const [tool,setTool]=useState<"select"|"rotate"|"ik">("select"),[over,overlay]=useState(true),[marks,markers]=useState(false),[guides,controls]=useState(false),[mesh,meshes]=useState(false);
  const [frame,scrub]=useState(0),[motion,animate]=useState(false);
  const mounted=useRef(true),generation=useRef(0);
  const key="mb-standard-draft@1", value=spec?.[group]?.[id];
  async function open(){
    const answer=await run<Result>("standard",{command:"open"});
    if(!answer||!mounted.current)return;
    const data=answer.result;setBase(data);let draft=data.spec;
    try{const saved=JSON.parse(localStorage.getItem(key)||"null");
      if(saved?.base===data.base_version)draft=saved.spec;
      else if(saved?.base){const rebased=await run<Result>("standard",{command:"rebase",previous:saved.base,base_version:data.base_version,spec:saved.spec});
        if(!rebased)return;setChanges(rebased.result.changes);}
    }catch{}
    setSpec(draft);setVersion(data.base_version);setReview(undefined);setPast([]);setFuture([]);
  }
  useEffect(()=>{mounted.current=true;void open();return()=>{mounted.current=false;};},[]);
  useEffect(()=>{setRaw(JSON.stringify(value??{},null,2));},[value,group,id]);
  useEffect(()=>{if(spec&&base&&!changes.length)try{localStorage.setItem(key,JSON.stringify({base:base.base_version,spec}));}catch{error("本机草案缓存已满，请先预演并导出参考。");}},[spec,base,changes]);
  function update(next:Spec,remember=true){if(spec&&remember)setPast(x=>[...x.slice(-39),spec]);setSpec(next);setFuture([]);setReview(undefined);animate(false);generation.current++;}
  function setEntry(g:string,k:string,data:any){
    if(!spec)return;const draft={...spec,[g]:{...spec[g]}};
    if(data===undefined||data===null)delete draft[g][k];else draft[g][k]=data;
    update(draft);
  }
  function field(k:string,v:any){if(value)setEntry(group,id,{...value,[k]:v});}
  function mirror(){
    if(!base||!spec)return;
    const other=id.slice(0,-1)+(id.endsWith("_l")?"r":"l"),original=base.spec.joints[id],counterpart=base.spec.joints[other];
    if(!original||!counterpart||!spec.joints[other])return;
    const reflect=[[-1,0,0],[0,1,0],[0,0,1]],transpose=identity.map((_,i)=>original.reference_axes.map(row=>row[i]));
    const turn=matrixProduct(matrixProduct(matrixProduct(reflect,value.reference_axes),transpose),reflect);
    const delta=mul(reflect,value.reference_position_m.map((x:number,i:number)=>x-original.reference_position_m[i]));
    setEntry("joints",other,{...spec.joints[other],reference_axes:matrixProduct(turn,counterpart.reference_axes),
      reference_position_m:delta.map((x,i)=>x+counterpart.reference_position_m[i])});
  }
  function applyProperties(){
    try{
      const data=JSON.parse(raw);
      if(group==="joints"&&(!Array.isArray(data.reference_position_m)||data.reference_position_m.length!==3||
        !Array.isArray(data.reference_axes)||data.reference_axes.length!==3||data.reference_axes.some((r:any)=>!Array.isArray(r)||r.length!==3)))throw Error("实体骨需要三维位置与 3 × 3 参考轴");
      if(group!=="semantic_slots"&&(!data||typeof data!=="object"))throw Error("请输入对象属性");
      if(group==="semantic_slots"&&typeof data!=="string")throw Error("请输入语义槽位名称");
      setEntry(group,id,data);
    }catch(e){error(String(e));}
  }
  const view=useMemo(()=>spec&&rigView(spec,"v2",marks,guides),[spec,marks,guides]);
  const views=useMemo(()=>{
    if(!view||!base)return [];
    const list:SkeletonView[]=[];
    if(over)list.push(rigView(base.spec,"target",false,false));
    if(source&&over)list.push({kind:"source",names:source.names,parents:source.parents,frames:1,color:0xf57b77,samples:new Float32Array(source.positions.flat())});
    if(motion&&review?.result.motion&&spec){
      const joints=Object.keys(review.result.spec.joints);
      list.push({kind:"v2",names:joints,parents:joints.map(n=>joints.indexOf(spec.joints[n].parent||"")),frames:review.result.motion.length,color:view.color,samples:new Float32Array(review.result.motion.flat(2))});
    }else list.push(view);
    return list;
  },[base,view,source,over,motion,review,spec]);
  const surfaces=useMemo(()=>mesh&&spec&&!motion?Object.values<any>(spec.proxy_meshes).flatMap(p=>{
    const j=spec.joints[p.parent];return j?[{center:mul(j.reference_axes,p.local_center_m).map((x,i)=>x+j.reference_position_m[i]),axes:matrixProduct(j.reference_axes,p.local_axes),radii:p.radii_m}]:[];
  }):[],[spec,mesh,motion]);
  async function preview(){
    const rev=generation.current;
    const result=await run<Result>("standard",{command:"preview",base_version:base?.base_version,spec});
    if(result&&rev===generation.current){setReview(result);scrub(0);}
  }
  async function loadFbx(){
    if(!spec||!base)return;
    const file=path.trim()||await pickSource();if(!file)return;setPath(file);
    const result=await run<Result>("standard",{command:"import",source:file,base_version:base.base_version,spec,choices});
    if(result){setChanges(result.result.changes);setPending(result.result.pending);setReview(undefined);}
  }
  function accept(rows:Delta[]){
    if(!spec)return;
    const next=structuredClone(spec);for(const d of rows){if(d.after===null)delete next[d.group][d.id];else next[d.group][d.id]=d.after;}
    update(next);setChanges(changes.filter(d=>!rows.includes(d)));
  }
  async function publish(rollback:boolean){
    if(!base||!reviewer.trim())return;
    const result=await run("standard",{command:rollback?"activate":"publish",base_version:base.base_version,
      version:rollback?version:review?.result.version,reviewed:review?.id,reviewer,generation:base.history.length});
    if(result){localStorage.removeItem(key);await open();}
  }
  async function download(unit:string){
    if(!review)return;
    try{await exportFile(review.id,"reference_"+unit);}
    catch(e){error(String(e));}
  }
  function switchGroup(g:string){groupBy(g);select(Object.keys(spec?.[g]||{})[0]||"");}
  function pick(k:string){if(!spec||!k)return;groupBy(spec.joints[k]?"joints":spec.markers[k]?"markers":"controls");select(k);}
  return <section className="workspace standard" aria-label="标准骨架审定">
    <aside className="panel left"><div className="panel-title"><h2>标准结构草案</h2></div>
      <select aria-label="结构类型" value={group} onChange={e=>switchGroup(e.target.value)}>{Object.entries(groups).map(([k,n])=><option key={k} value={k}>{n}</option>)}</select>
      <div className="joint-list">{Object.keys(spec?.[group]||{}).map(n=>{let depth=0,p=spec?.joints[n]?.parent;const seen=new Set([n]);while(group==="joints"&&p&&!seen.has(p)){seen.add(p);depth++;p=spec?.joints[p]?.parent;}return <button key={n} className={"joint "+(id===n?"selected":"")} style={{paddingLeft:8+depth*8}} onClick={()=>select(n)}>{spec?.[group][n]?.fbx_name||n}</button>;})}</div>
      <input aria-label="新增稳定 ID" placeholder="新增稳定 ID" value={newId} onChange={e=>setNewId(e.target.value)}/>
      <button disabled={busy||!newId||!!spec?.[group]?.[newId]||!value} onClick={()=>{const item=structuredClone(value);if(group==="joints"){item.parent=id;delete item.fbx_name;item.reference_position_m[1]+=.04;}setEntry(group,newId,item);select(newId);setNewId("");}}>新增{groups[group]}</button>
    </aside>
    <section className="stage"><div className="stage-head"><div><h1>标准参考姿态</h1><p>草案 · {Object.keys(spec?.joints||{}).length} 骨 · {base?.base_version.slice(0,12)}</p></div></div>
      <div className="view-toolbar">{(["select","rotate","ik"] as const).map((t,i)=><button key={t} aria-pressed={tool===t} onClick={()=>setTool(t)}>{["选择","旋转","平移"][i]}</button>)}
        <button aria-pressed={over} onClick={()=>overlay(!over)}>参考叠加</button><button aria-pressed={marks} onClick={()=>markers(!marks)}>定位点</button>
        <button aria-pressed={guides} onClick={()=>controls(!guides)}>控件</button><button aria-pressed={mesh} onClick={()=>meshes(!mesh)}>代理网格</button></div>
      <div className="viewport"><Viewport views={views} surfaces={surfaces} frame={motion?frame:0} picked={id} pickKind="v2" sceneKey={"standard-"+base?.base_version} tool={motion?"select":tool}
        space="world" canRotate={group==="joints"} canMove={group==="joints"} onPick={pick} onTool={setTool} onClear={()=>{}} onManipulate={()=>{}}
        onTranslate={d=>field("reference_position_m",value.reference_position_m.map((x:number,i:number)=>x+d[i]))}
        onRotate={q=>{if(view){const p=view.names.indexOf(value.parent);field("reference_axes",axes(orientation(view,0,p).multiply(q)));}}}/></div>
      {review?.result.motion&&<label><input type="checkbox" checked={motion} onChange={e=>animate(e.target.checked)}/> 预演肘膝与躯干 <input type="range" min="0" max={review.result.motion.length-1} value={frame} onChange={e=>scrub(+e.target.value)}/> 第 {frame} 帧</label>}
    </section>
    <aside className="panel right"><div className="panel-title"><h2>修改与确认</h2></div><div className="standard-fields">
      <strong>{id}</strong>{group==="joints"&&value&&<>
        <label>FBX 名称<input value={value.fbx_name??id} onChange={e=>field("fbx_name",e.target.value)}/></label>
        <label>父关节<select value={value.parent||""} onChange={e=>field("parent",e.target.value||null)}><option value="">场景根</option>{Object.keys(spec!.joints).filter(n=>n!==id).map(n=><option key={n}>{n}</option>)}</select></label>
        <label>世界位置（米）</label><div className="fields">{value.reference_position_m.map((v:number,i:number)=><input aria-label={"世界位置 "+"XYZ"[i]} type="number" key={i} value={v} step=".005" onChange={e=>field("reference_position_m",value.reference_position_m.map((x:number,j:number)=>i===j?Number(e.target.value):x))}/>)}</div></>}
      {group==="joints"&&/_[lr]$/.test(id)&&base?.spec.joints[id]&&<button onClick={mirror}>镜像改动到对侧</button>}
      <details key={id+group}><summary>编辑完整属性与引用</summary><textarea aria-label="属性 JSON" value={raw} onChange={e=>setRaw(e.target.value)}/><button onClick={applyProperties}>应用属性</button></details>
      <div className="fields"><button disabled={!value} onClick={()=>{setEntry(group,id,null);select("");}}>从草案移除</button>
        <button disabled={!past.length} onClick={()=>{setFuture([spec!,...future]);setSpec(past.at(-1));setPast(past.slice(0,-1));setReview(undefined);animate(false);generation.current++;}}>撤销</button>
        <button disabled={!future.length} onClick={()=>{setPast([...past,spec!]);setSpec(future[0]);setFuture(future.slice(1));setReview(undefined);animate(false);generation.current++;}}>重做</button></div>
      <label>DCC 参考 FBX<input value={path} placeholder="粘贴路径或选择文件" onChange={e=>{setPath(e.target.value);choose({});setPending({});setChanges([]);}}/></label>
      <button disabled={busy||!spec} onClick={()=>void loadFbx()}>读取 FBX 差异</button>
      {Object.entries(pending).map(([n,options])=><label key={n}>{n}<select value={choices[n]||""} onChange={e=>choose({...choices,[n]:e.target.value})}><option value="">选择对应骨点</option><option value="@new">作为新增关节</option>{[...new Set([...options,...Object.keys(spec!.joints),...Object.keys(spec!.markers)])].map(k=><option key={k}>{k}</option>)}</select></label>)}
      {!!changes.length&&<><button onClick={()=>accept(changes)}>接受全部 {changes.length} 处变更</button>{changes.map(d=><details key={d.group+d.id}><summary>{groups[d.group]} · {d.id}</summary><pre>{JSON.stringify(d,null,2)}</pre><button onClick={()=>accept([d])}>接受</button><button onClick={()=>setChanges(changes.filter(v=>v!==d))}>舍弃</button></details>)}</>}
      <button disabled={busy||!!changes.length} onClick={()=>void open()}>刷新并比较已发布版本</button>
      <button className="button primary" disabled={busy||!spec||!!changes.length||!!Object.keys(pending).length} onClick={()=>void preview()}>构建预演并校验</button>
      {review&&<><small>已校验 {review.result.version.slice(0,12)} · {review.result.changes.length} 处差异</small><details><summary>检查发布差异与 SDK 结果</summary><pre>{JSON.stringify({changes:review.result.changes,checks:review.result.checks},null,2)}</pre></details><div className="fields"><button onClick={()=>void download("m")}>米制 FBX</button><button onClick={()=>void download("cm")}>厘米制 FBX</button></div></>}
      <label>技术美术确认人<input value={reviewer} onChange={e=>sign(e.target.value)}/></label>
      <button disabled={busy||!review||!reviewer.trim()||!!changes.length} onClick={()=>void publish(false)}>确认此指纹并发布</button>
      <details><summary>已发布版本与回滚</summary><select value={version} onChange={e=>setVersion(e.target.value)}>{[...new Set([base?.default_standard,"builtin",...(base?.history||[]).map(v=>v[0])])].filter((v):v is string=>!!v).map(v=><option key={v} value={v}>{v===base?.default_standard?"基础人体 T-pose":v==="builtin"?"历史 V2":v}</option>)}</select>
        <button disabled={busy||version===base?.base_version||!reviewer.trim()} onClick={()=>void publish(true)}>恢复此版本为默认</button></details>
    </div></aside></section>;
}
