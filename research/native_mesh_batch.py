"""BBK native Biped repair and synchronized source/output skinned video review."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import quote

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT), str(PROJECT.parent / 'work/motion-bridge-preview-runtime')]
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import moderngl as gl
from PIL import Image, ImageDraw, ImageFont
from fbxpipe.core import FbxFile, fbx, fbx_matrix_np, time_from_ticks
from fbxpipe.skinning import skinned_meshes
from rig_v2.native_skin import skin_drivers
from product.native_batch import exclusive
from product.workflow import file_hash, read_json

# BBK M_CMN_Base surface selection and GPU skinning, adapted from the BBK preview trials.
COL={'Shoe':(.76,.78,.77),'Bottom':(.68,.73,.75),'Top':(.27,.52,.66),'Head':(.76,.56,.44),'Arm':(.76,.55,.42),'HandLeft':(.76,.55,.42),'HandRight':(.76,.55,.42),'Hat':(.18,.30,.40),'Teeth':(.82,.77,.71),'EyeLeft':(.32,.27,.24),'EyeRight':(.32,.27,.24)}
def model_data(reference):
 items=[]
 with FbxFile(reference) as f:
  rest=f.rest_global_matrices();parents={b.name:b.parent for b in f.bones}
  for node,mesh,skins in skinned_meshes(f):
   tag=node.GetName().split('_')[3]
   if tag not in COL or not node.GetName().endswith('LOD2' if tag in ('Arm','Teeth','EyeLeft','EyeRight') else 'LOD0'):continue
   pivot=fbx().FbxNode.EPivotSet.eSourcePivot
   geom=fbx_matrix_np(fbx().FbxAMatrix(node.GetGeometricTranslation(pivot),node.GetGeometricRotation(pivot),node.GetGeometricScaling(pivot)))
   points=np.array([tuple(mesh.GetControlPointAt(i))[:3]+(1.,) for i in range(mesh.GetControlPointsCount())])@geom.T
   tri=[]
   for k in range(mesh.GetPolygonCount()):
    ids=[mesh.GetPolygonVertex(k,j) for j in range(mesh.GetPolygonSize(k))]
    tri.extend((ids[0],ids[j-1],ids[j]) for j in range(2,len(ids)))
   chunks=[];weight=np.zeros(len(points))
   for skin in skins:
    assert not any(skin.GetControlPointBlendWeights())
    for j in range(skin.GetClusterCount()):
     c=skin.GetCluster(j);ids=np.array(c.GetControlPointIndices(),int);w=np.array(c.GetControlPointWeights())
     if not len(ids):continue
     assert len(set(ids))==len(ids) and c.GetLinkMode().name in ('eNormalize','eTotalOne')
     lb=fbx().FbxAMatrix();mb=fbx().FbxAMatrix();c.GetTransformLinkMatrix(lb);c.GetTransformMatrix(mb)
     pt=points[ids]@(np.linalg.inv(fbx_matrix_np(lb))@fbx_matrix_np(mb)).T
     chunks.append((ids,w[:,None]*pt,c.GetLink().GetName()))
     weight[ids]+=w
   assert np.min(weight[np.unique(tri)])>.999,(tag,weight.min())
   items.append((tag,np.array(tri,dtype='i4'),chunks,weight))
 assert set(t for t,*_ in items)==set(COL),[t for t,*_ in items]
 return items,rest,parents
W,H=1920,576
VERT="""#version 330
uniform mat4 bones[64]; uniform mat4 cam; in vec4 ids; in vec4 a;in vec4 b;in vec4 c;in vec4 d;in vec3 col;
out vec3 pos;out vec3 color;
void main(){pos=.01*(bones[int(ids.x)]*a+bones[int(ids.y)]*b+bones[int(ids.z)]*c+bones[int(ids.w)]*d).xyz;gl_Position=cam*vec4(pos,1);color=col;}"""
FRAG="""#version 330
in vec3 pos;in vec3 color;out vec4 frag;
void main(){vec3 normal=normalize(cross(dFdx(pos),dFdy(pos)));float l=.58+.40*abs(dot(normal,normalize(vec3(-.4,.9,.6))));frag=vec4(mix(color,vec3(1.,.35,.16),pos.y < -.001 ? .48 : 0.)*l,1);}"""
LINE="""#version 330
in vec3 p;uniform mat4 cam;out vec3 world;
void main(){world=p;gl_Position=cam*vec4(p,1);}"""
COLOR="""#version 330
in vec3 world; uniform vec3 color; uniform int grid;out vec4 frag;
void main(){if(grid==1){vec2 p=world.xz*4.;vec2 t=abs(fract(p-.5)-.5)/max(fwidth(p),vec2(.001));frag=vec4(mix(vec3(.13,.16,.19),vec3(.34,.39,.41),1.-min(min(t.x,t.y),1.)),1.);}else{frag=vec4(color,1.);}}"""
def setup(reference):
    items,rest,parents=model_data(reference)
    weights=sorted({name for _,_,groups,_ in items for _,_,name in groups})
    packed=[];tri=[];base=0
    for tag,faces,groups,total in items:
        a=np.zeros((len(total),23),"f4")
        count=np.zeros(len(total),int)
        for ids,pts,name in groups:
            ix=count[ids];assert ix.max()<4
            a[ids,ix]=weights.index(name)
            a[ids[:,None],4+4*ix[:,None]+np.arange(4)]=pts/np.maximum(total[ids,None],1.e-10)
            count[ids]+=1
        a[:,20:]=COL[tag]
        tri.append(faces+base);base+=len(total);packed.append(a)
    ctx=gl.create_standalone_context()
    fb=ctx.simple_framebuffer((W,H));fb.use()
    prog=ctx.program(vertex_shader=VERT,fragment_shader=FRAG)
    mesh=ctx.vertex_array(prog,[(ctx.buffer(np.concatenate(packed).tobytes()),"4f 4f 4f 4f 4f 3f","ids","a","b","c","d","col")],ctx.buffer(np.concatenate(tri).astype("i4").tobytes()))
    lines=ctx.program(vertex_shader=LINE,fragment_shader=COLOR)
    floor=ctx.vertex_array(lines,[(ctx.buffer(np.array([[-100,0,-100],[100,0,-100],[-100,0,100],[100,0,100]],"f4").tobytes()),"3f","p")])
    if len(weights)>64: raise ValueError('Too many skin influences')
    return ctx,fb,prog,mesh,lines,floor,weights,rest,parents

def camera(pos,heading):
    z=heading+np.array([0,.095,0]);z/=np.linalg.norm(z)
    x=np.cross([0,1,0],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    axes=np.stack([x,y,z])
    pts=pos.reshape(-1,3)@axes[:2].T
    lo,hi=pts.min(0),pts.max(0)
    span=max(1.6,(hi[1]-lo[1])*1.32,(hi[0]-lo[0])*1.25*(H-38)/(W//4))
    sides=np.array([2*(H-38)/(W//4)/span,2/span,-.035])
    m=np.eye(4);m[:3,:3]=axes*sides[:,None];m[:2,3]=-(hi+lo)*.5*sides[:2]
    m[2,3]=-m[2,:3]@pos.reshape(-1,3)[0]
    return m.astype("f4")


def sample(f, ticks, drivers):
    names = list(dict.fromkeys(n for n, _ in drivers))
    idx = [names.index(n) for n, _ in drivers]
    offsets = np.stack([offset for _, offset in drivers])
    nodes = [f.bone_by_name[n].node for n in names]
    mats = np.broadcast_to(np.eye(4, dtype="f4"), (len(ticks),64,4,4)).copy()
    for i, tick in enumerate(ticks):
        t = time_from_ticks(tick)
        world = np.array([fbx_matrix_np(n.EvaluateGlobalTransform(t)) for n in nodes])
        mats[i,:len(idx)] = world[idx] @ offsets
    if not np.isfinite(mats).all():
        raise ValueError("无效蒙皮变换")
    return mats


def render(view, q, mp4):
    ctx,fb,prog,mesh,lines,floor,weights,rest,parents = view
    with FbxFile(Path(q['source'])) as a, FbxFile(Path(q['output'])) as b:
        for f in (a,b):
            f.set_stack(f.take(q['take']))
            if not np.allclose(f.axis_to_canonical(),np.eye(3)) or f.meters_per_unit!=.01:
                raise ValueError("需要与参考蒙皮一致的厘米 Y-up 骨架")
        ticks = a.sample_ticks()
        fps = a.fps_fraction
        if ticks!=b.sample_ticks() or fps!=b.fps_fraction or len(ticks)!=q["frames"]:
            raise ValueError("源与输出时钟不一致")
        mapping,_ = skin_drivers(a,weights,rest,parents,.01)
        drivers = [(mapping[n][0].GetName(),mapping[n][1]) for n in weights]
        tracks = [sample(f,ticks,drivers) for f in (a,b)]
        def hip(side):
            node = a.bone_by_name['Bone_Bip001_'+side+'_Thigh'].node
            return fbx_matrix_np(node.EvaluateGlobalTransform(time_from_ticks(ticks[0])))[:3,3]
        right = hip('L')-hip('R')
    right[1] = 0
    if np.linalg.norm(right)<1.e-5:
        right = np.array([1.,0,0])
    right /= np.linalg.norm(right)
    pts = np.concatenate([m[:,:len(weights),:3,3]*.01 for m in tracks],axis=1)
    cams = [camera(pts,h) for h in (np.cross(right,[0,1,0]),right)]
    tmp = mp4.with_suffix('.partial.mp4')
    args = ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo',
            '-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate',str(fps),'-i','pipe:0',
            '-an','-filter_threads','1','-c:v','libx264','-threads','3','-preset','veryfast',
            '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",18)
    head = Image.new('RGB',(W,38),'#14212c')
    draw = ImageDraw.Draw(head)
    for j,label in enumerate(['正面   /   源动画','正面   /   修复输出','侧面   /   源动画','侧面   /   修复输出']):
        draw.text((j*W//4+16,6),label,font=font,fill=('#ffb587','#5bdfda')[j%2])
    frame = np.empty((H,W,3),'u1')
    frame[:38] = np.asarray(head)
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        try:
            for i in range(len(ticks)):
                fb.use()
                fb.clear(.08,.10,.12,depth=1)
                ctx.enable(gl.DEPTH_TEST)
                for k,cam in enumerate(cams):
                    c = cam.T.tobytes()
                    lines["cam"].write(c)
                    lines["grid"].value=1
                    prog["cam"].write(c)
                    for j,m in enumerate(tracks):
                        ctx.viewport=((2*k+j)*W//4,0,W//4,H-38)
                        ctx.disable(gl.DEPTH_TEST)
                        floor.render(gl.TRIANGLE_STRIP)
                        ctx.enable(gl.DEPTH_TEST)
                        prog["bones"].write(m[i].transpose(0,2,1).tobytes())
                        mesh.render()
                pixels=fb.read(viewport=(0,0,W,H-38),components=3,alignment=1)
                frame[38:] = np.frombuffer(pixels,"u1").reshape(H-38,W,3)[::-1]
                frame[:,W//4::W//4] = [64,79,89]
                if i==0:
                    Image.fromarray(frame).save(mp4.with_suffix('.jpg'),quality=93)
                proc.stdin.write(memoryview(frame))
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg 编码失败")
    stream = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_packets',
        '-select_streams','v:0','-show_entries','stream=nb_read_packets,avg_frame_rate,width,height,codec_name',
        '-of','json',str(tmp)]))['streams'][0]
    if (int(stream['nb_read_packets']),Fraction(stream['avg_frame_rate']),stream['width'],
            stream['height'],stream['codec_name'])!=(len(ticks),fps,W,H,'h264'):
        raise ValueError('视频回读不符')
    tmp.replace(mp4)


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>BBK · 骨骼与蒙皮对比</title>
<style>
body{background:#101922;color:#e0ebf3;font:15px/1.65 "Microsoft YaHei",sans-serif;max-width:1480px;margin:auto;padding:16px 3vw}
header{position:sticky;top:0;z-index:2;padding:12px 0;background:#101922}h1{font-size:24px;margin:0}
input,button,select{font:inherit;color:inherit;border:1px solid #415365;background:#203042;border-radius:6px;padding:5px 10px;margin:4px}
button{cursor:pointer}input{width:clamp(200px,32vw,450px)}a{color:#77ded3;margin-right:17px}
article{background:#192734;padding:16px;margin:0 0 24px;border-radius:9px;overflow-wrap:anywhere}
video{width:100%;aspect-ratio:10/3;display:block;background:#111c26;margin:10px 0}summary{cursor:pointer}
b{color:#ffc184}small{font-size:14px;color:#b0c2ce}strong{font-size:18px}
button[aria-pressed=true]{background:#85e2d6;color:#0e2532;border-color:#85e2d6;font-weight:bold}
button:disabled{opacity:.5;cursor:default}video.bones{aspect-ratio:4}
.tools{display:flex;flex-wrap:wrap;align-items:center;gap:4px}.tools span{font-variant-numeric:tabular-nums}
.tools input{width:64px;padding:5px;text-align:center}
.src{color:#ff8679}.fit{color:#69bcff}#stats{display:inline-block;margin-right:18px}
@media(max-width:850px){header{position:static}body{padding:8px}article{padding:8px}}
</style><h1>BBK　/　骨骼与蒙皮对比</h1>
<small>纯骨骼　<span class="src">● 源动画</span>　<span class="fit">● 修复输出</span>　正面与侧面各含源、叠加、输出。灰线为世界零高度，长距离移动时相机水平跟随源骨盆。蒙皮橙色标记低于零高度超过 1 mm 的部分。实际接触面可能不同。</small>
<header><div id="stats"></div><input id="query" placeholder="搜索动作名、提示或处理结果"><select id="state">
<option>全部</option><option>待复核</option><option>已修复</option><option>保持原样</option><option>失败</option><option>视频异常</option><option>已有视频</option></select><br>
<button id="bones">纯骨骼</button><button id="skin">蒙皮</button>
<button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button>
<a href="清单.csv">清单</a><a href="待复核.csv">待复核</a><a href="失败.csv">失败</a></header>
<main></main><script>
const data=__ROWS__, el=id=>document.getElementById(id), main=document.querySelector("main");
let p=0, useBones=data.some(r=>r.bones), switches=[];
function selectView(bones){
 useBones=bones;
 el('bones').setAttribute('aria-pressed',String(bones));
 el('skin').setAttribute('aria-pressed',String(!bones));
 for(const swap of switches)swap()
}
el('bones').onclick=()=>selectView(true);el('skin').onclick=()=>selectView(false);
el('bones').disabled=!data.some(r=>r.bones);el('skin').disabled=!data.some(r=>r.video);
selectView(useBones);
function show(index){
 const s=el('state').value,q=el('query').value.toLowerCase();
 const found=data.filter(r=>(s==='全部'||s===r.status||(s==='视频异常'&&(r.error||r.boneError))||(s==='已有视频'&&(r.video||r.bones)))&&
 [r.name,r.reason,r.error,r.result].join(' ').toLowerCase().includes(q));
 let pages=Math.max(1,Math.ceil(found.length/10));p=Math.max(0,Math.min(index,pages-1));
 el('page').textContent=(p+1)+' / '+pages+' 页 · '+found.length+' 条';
 el('stats').textContent='共 '+data.length+' 条　骨骼 '+data.filter(r=>r.bones).length+'　蒙皮 '+data.filter(r=>r.video).length+'　待复核 '+data.filter(r=>r.status==='待复核').length+'　视频异常 '+data.filter(r=>r.error||r.boneError).length;
 for(const v of document.querySelectorAll('video'))v.pause();
 main.replaceChildren();switches=[];
 for(const r of found.slice(p*10,p*10+10)){
 const box=document.createElement('article');main.append(box);
 function add(tag,text,p=box){let t=document.createElement(tag);t.textContent=text;p.append(t);return t}
 add('strong',r.name);add('b','　'+r.status+'　'+r.result);add('small','　'+r.frames+' 帧　'+r.fps+' fps');
 if(r.video||r.bones){
   const v=add('video',''),tools=add('div','');tools.className='tools';v.controls=true;v.preload='none';
   const parts=r.fps.split('/').map(Number),fps=parts[0]/(parts[1]||1),n=Number(r.frames);
   const prev=add('button','−1 帧',tools),jump=add('input','',tools),counter=add('span','/ '+n,tools),next=add('button','+1 帧',tools),slow=add('button','0.25×',tools);
   jump.type='number';jump.min=1;jump.max=n;jump.setAttribute('aria-label','跳到帧（从 1 开始）');
   let last=0;
   function label(i){last=Math.max(0,Math.min(n-1,i));if(document.activeElement!==jump)jump.value=last+1}
   function seek(i){
     v.pause();label(i);jump.value=last+1;
     if(!v.readyState){
       v.onloadedmetadata=()=>{v.currentTime=(last+.1)/fps};
       v.preload='auto';v.load();
     }else v.currentTime=(last+.1)/fps
   }
   jump.onfocus=()=>v.pause();jump.onchange=()=>seek(Math.round(Number(jump.value)||1)-1);
   jump.onkeydown=e=>{if(e.key==='Enter')jump.blur()};
   prev.onclick=()=>seek(last-1);next.onclick=()=>seek(last+1);
   slow.onclick=()=>{v.defaultPlaybackRate=v.playbackRate=v.playbackRate===1 ? .25 : 1;slow.setAttribute('aria-pressed',String(v.playbackRate===.25))};
   v.ontimeupdate=()=>{if(v.readyState>=2)label(Math.floor(v.currentTime*fps+.001))};
   v.onplay=()=>document.querySelectorAll('video').forEach(w=>{if(w!==v)w.pause()});
   function swap(){
     const url=useBones?r.bones:r.video;
     if(!url){v.pause();v.hidden=true;v.style.display='none';tools.style.display='none';return}
     v.hidden=false;v.style.display='block';tools.style.display='flex';
     if(v.getAttribute('src')===url)return;
     const resume=!v.paused,at=resume?Math.min(n-1,Math.floor(v.currentTime*fps)):last,rate=v.playbackRate;
     v.pause();v.poster=url.slice(0,-4)+'.jpg';v.className=useBones?'bones':'';
     v.onloadedmetadata=()=>{if(at)v.currentTime=(at+.1)/fps;v.playbackRate=rate;if(resume)v.play().catch(()=>{})};
     v.preload=at||resume?'auto':'none';v.src=url;label(at)
   }
   switches.push(swap);swap()
 }
 if(r.error||r.boneError)add('p',[r.error,r.boneError].filter(Boolean).join(' · '));
 for(const [title,url] of [['源 FBX',r.src],['输出 FBX',r.fit],['质量记录',r.qa],['纯骨骼 MP4',r.bones],['蒙皮 MP4',r.video]])if(url)add('a',title).href=url;
 const d=add('details','');add('summary','路径和校验信息',d);add('div',r.path,d);add('div',r.output,d);add('p',r.reason,d)
 }
 window.scrollTo(0,0)
}
el('query').oninput=el('state').onchange=()=>show(0);el('prev').onclick=()=>show(p-1);el('next').onclick=()=>show(p+1);show(0)
</script></html>"""


def publish(out,rows):
    data=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    temp=out/'all.partial.html'
    temp.write_text(PAGE.replace('__ROWS__',data),encoding='utf-8')
    temp.replace(out/'all.html')


def listing(out):
    rows=[]
    with (out/'清单.csv').open(encoding='utf-8-sig',newline='') as f:
        for item in csv.DictReader(f):
            src=Path(item['源动画'])
            def link(key):
                return quote(Path(item[key]).relative_to(out).as_posix()) if item[key] else ''
            rows.append(dict(name=src.stem,path=str(src),output=item['输出文件'],src=src.as_uri(),
                fit=link('输出文件'),qa=link('质量报告'),status=item['状态'],result=item['处理结果'],
                frames=item['帧数'],fps=item['帧率'],reason=item['原因'],error='',video=''))
    return rows


def index_videos(out):
    """Rebuild the offline review from verified caches, without writing either FBX."""
    rows=listing(out)
    missing=0
    for r in rows:
        if not r['output']:
            r['error']='未输出 FBX'
            missing+=1
            continue
        stem=Path(r['output']).stem
        try:
            q=read_json(out/'qa'/stem/'quality.json')
            identity=[q['source_sha256'],q['output_sha256'],q['take']]
        except (KeyError,OSError,ValueError) as exc:
            r['error']='质量记录异常 · '+str(exc)
            missing+=1
            continue
        for folder,field,error in [('media','video','error'),('skeleton','bones','boneError')]:
            mp4=out/folder/(stem+'.mp4')
            try:
                cache=read_json(mp4.with_suffix('.json'))
                if not mp4.with_suffix('.jpg').is_file() or file_hash(mp4)!=cache['digest']:
                    raise ValueError('视频指纹不符或缺首帧')
                if (cache['key'][2:5] if field=='video' else cache['key'][1:4])!=identity:
                    raise ValueError('与质量记录的源文件、输出或 take 不一致')
                r[field]=quote(mp4.relative_to(out).as_posix())
            except (KeyError,OSError,ValueError) as exc:
                r[error]=folder+' · '+str(exc)
                missing+=1
    publish(out,rows)
    print('视频索引',len(rows),'条 | 异常',missing,'|',out/'all.html',flush=True)
    return missing


def review(view,out,ref_hash):
    media=out/'media'
    media.mkdir(exist_ok=True)
    rows=listing(out)
    # Only renderer changes invalidate video caches. Recognize the initial full-script key.
    version=sha256(Path(__file__).read_bytes().split(b'PAGE = ')[0]).hexdigest()
    if version=='ececcd1dc77eac9beb46e91dc05c44b895d8f996113fb28ccf1d2c5037394d26':
        version='da1d42f1a85d90c9239b1d1796b2621e97589d5295171d354727ad8a9c4bfc76'
    stamp=time.monotonic()
    ready=reused=errors=0
    with (out/'logs/mesh.jsonl').open('a',encoding='utf-8') as log:
        for i,r in enumerate(rows,1):
            try:
                if not r['output']:
                    raise ValueError('没有输出 FBX，请查看本条修复记录')
                fit=Path(r['output'])
                q=read_json(out/'qa'/fit.stem/'quality.json')
                mp4=media/(fit.stem+'.mp4')
                cache=mp4.with_suffix('.json')
                if (ref_hash!=q['reference_sha256'] or file_hash(fit)!=q['output_sha256'] or
                        file_hash(Path(r['path']))!=q['source_sha256']):
                    raise ValueError('参考、源或输出文件与修复记录不匹配')
                key=[version,ref_hash,q['source_sha256'],q['output_sha256'],q['take']]
                try:
                    old=read_json(cache)
                except (OSError,ValueError):
                    old={}
                if (old.get('key')==key and mp4.exists() and mp4.with_suffix('.jpg').exists()
                        and old.get('digest')==file_hash(mp4)):
                    reused+=1
                else:
                    render(view,q,mp4)
                    cache.write_text(json.dumps(dict(key=key,digest=file_hash(mp4))),encoding='utf-8')
                r['video']=quote(mp4.relative_to(out).as_posix())
                ready+=1
            except Exception as exc:
                errors+=1
                r['error']=f'{type(exc).__name__} {exc}'
            print(json.dumps(dict(index=i,name=r['name'],video=r['video'],error=r['error']),
                    ensure_ascii=False),file=log,flush=True)
            if i==1 or i==len(rows) or i%100==0 or time.monotonic()-stamp>45:
                publish(out,rows)
                stamp=time.monotonic()
                print(f"蒙皮对比 {i}/{len(rows)} | 视频 {ready} | 复用 {reused} | 异常 {errors} | {out/'all.html'}",flush=True)
    return errors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,nargs='*')
    p.add_argument('--skin-reference',type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--skeleton-only',action='store_true',help='从现有清单补齐纯骨骼视频，保留原 FBX 和蒙皮视频')
    modes.add_argument('--index-only',action='store_true',help='只复核视频并生成页面')
    p.add_argument('--video-workers',type=int,default=10,choices=range(1,17))
    p.add_argument('--legpad-sources',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    out=args.output.resolve()
    if args.skeleton_only or args.index_only:
        if not (out/'清单.csv').is_file():
            p.error('没有修复清单')
        with exclusive(out):
            failed=0
            if args.skeleton_only:
                from research.native_skeleton_video import generate
                failed=generate(out,args.video_workers)
            return 2 if index_videos(out) or failed else 0
    if not args.source or not args.skin_reference:
        p.error('批处理需指定源文件或目录以及 --skin-reference')
    from research.native_skeleton_video import generate
    ref=args.skin_reference.resolve(strict=True)
    for tool in ('ffmpeg','ffprobe'):
        if not shutil.which(tool):
            p.error('没有找到 '+tool)
    ref_hash=file_hash(ref)
    view=setup(ref)
    cmd=[sys.executable,'-X','utf8','-u','-m','product.native_repair',
         *(str(s.resolve(strict=True)) for s in args.source),'--batch','--stable-biped',
         '--skin-reference',str(ref),'--output',str(out)]
    if args.legpad_sources:
        cmd+=['--legpad-sources',str(args.legpad_sources.resolve(strict=True))]
    manifest=out/'清单.csv'
    before=manifest.stat().st_mtime_ns if manifest.exists() else None
    code=subprocess.call(cmd,cwd=PROJECT)
    if code not in (0,1,2):
        return code
    with exclusive(out):
        if not manifest.exists() or manifest.stat().st_mtime_ns==before:
            raise RuntimeError('本轮没有生成新清单，停止渲染')
        errors=review(view,out,ref_hash)
        errors+=generate(out,args.video_workers)
        if index_videos(out) or errors:
            return 2
    return code


if __name__=='__main__':
    raise SystemExit(main())
