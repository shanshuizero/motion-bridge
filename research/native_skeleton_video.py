"""Native BBK skeleton QA. Read two FBX takes, no retargeting or mesh dependency."""
from pathlib import Path
import os, sys, json, csv, time, argparse, hashlib
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from urllib.parse import quote
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT.parent/'work/bbk-skeleton-runtime')]
os.environ['OPENBLAS_NUM_THREADS']='1'
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fbxpipe.core import FbxFile,time_from_ticks
from product.native_batch import exclusive

W,H=320,480
RED='#ff7769'
BLUE='#4aafff'
VERSION="bbk-skeleton-1"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_tracks(q):
    tracks=[]
    for key in ('source','output'):
        with FbxFile(q[key]) as f:
            f.set_stack(f.take(q['take']))
            if (not np.allclose(f.axis_to_canonical(),np.eye(3)) or
                    f.fps_fraction!=Fraction(q['fps']) or len(f.sample_ticks())!=q['frames']):
                raise ValueError('坐标轴或采样时钟不符')
            # Hide space drivers, prop handles and twist helpers. Keep the head/toe tips.
            tree=[(b.name,b.parent) for b in f.bones if b.name.startswith(('Bone_Bip001_','Bone_Bip008_'))
                  and not any(x in b.name.lower() for x in ('twist','blend','footsteps'))]
            if key=='source':
                nodes=tree
                ticks=f.sample_ticks()
                names=[n for n,p in nodes]
                edges=[(names.index(p),j) for j,(n,p) in enumerate(nodes) if p in names]
                if len(edges)<18: raise ValueError('有效关节过少')
            elif dict(nodes)!=dict(tree) or f.sample_ticks()!=ticks:
                raise ValueError('两文件层级或采样点不一致')
            bones=[f.bone_by_name[n].node for n in names]
            xyz=np.empty((len(ticks),len(names),3))
            for i,t in enumerate(ticks):
                at=time_from_ticks(t)
                for j,b in enumerate(bones):
                    v=b.EvaluateGlobalTransform(at).GetT()
                    xyz[i,j]=v[0],v[1],v[2]
            tracks.append(xyz*f.meters_per_unit)
    pos=np.stack(tracks)
    if not np.isfinite(pos).all(): raise ValueError("无效关节位置")
    lateral=pos[0,0,names.index('Bone_Bip001_L_Thigh')]-pos[0,0,names.index('Bone_Bip001_R_Thigh')]
    lateral[1]=0
    lateral=lateral/np.linalg.norm(lateral) if np.linalg.norm(lateral)>1.e-6 else np.array([1.,0.,0.])
    return pos,names,edges,lateral

@lru_cache(maxsize=1)
def header():
    im=Image.new('RGB',(W*6,32),'#162433')
    d=ImageDraw.Draw(im)
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",16)
    for i in range(6):
        d.text((W*i+12,4),('正面' if i<3 else '侧面')+'   /   '+['源骨架','叠加对比','修复输出'][i%3],
               font=font,fill=(RED,'#e1e9ee',BLUE)[i%3])
    return im

def project(pos,names,edges,lateral):
    bg=Image.new('RGB',(W*6,H),'#101a25')
    bg.paste(header())
    d=ImageDraw.Draw(bg)
    frames=[]
    for k,h in enumerate([lateral,-np.cross(lateral,[0,1,0])]):
        # Orthographic views. Follow large horizontal travel with the same displacement for both takes.
        x=pos@h
        y=pos[...,1]
        center=x[0,:,names.index('Bone_Bip001_Pelvis')]
        if np.ptp(x)>3.2:
            x=x-center[None,:,None]
        scale=min((W-40)/max(.65,np.ptp(x)),(H-72)/max(1.45,np.ptp(y)))
        floor=H/2+16+(y.max()+y.min())*.5*scale
        sx=(x-(x.min()+x.max())*.5)*scale+W/2
        sy=floor-y*scale
        frames.append(np.rint(np.stack([sx,sy],axis=-1)).astype('i4'))
        for m in range(3):
            left=(3*k+m)*W
            for row in np.arange(floor%(.25*scale),H,.25*scale):
                if row>32:d.line((left,row,left+W-1,row),fill='#1e2d39')
            if 34<floor<H:
                d.line((left,floor,left+W-1,floor),fill='#82949e',width=2)
            d.line((left,0,left,H),fill='#324250')
    main=[i for i,n in enumerate(names) if 'Finger' not in n]
    wide=[(i,j) for i,j in edges if j in main]
    fine=[(i,j) for i,j in edges if j not in main]
    return bg,frames,main,wide,fine

def video(q,path):
    bg,views,main,wide,fine=project(*read_tracks(q))
    fps=Fraction(q['fps'])
    tmp=path.with_suffix('.partial.mp4')
    with av.open(str(tmp),'w',options={'movflags':'+faststart'}) as dest:
        stream=dest.add_stream('libx264',rate=fps)
        stream.width=W*6
        stream.height=H
        stream.pix_fmt='yuv420p'
        stream.thread_count=1
        stream.options={'preset':'ultrafast','crf':'16','tune':'zerolatency'}
        for t in range(q['frames']):
            im=bg.copy()
            d=ImageDraw.Draw(im)
            for k,view in enumerate(views):
                for m,j,width in [(0,0,4),(1,0,7),(1,1,3),(2,1,4)]:
                    pts=view[j,t].copy()
                    pts[:,0]+=(3*k+m)*W
                    xy=pts.tolist()
                    color=(RED,BLUE)[j]
                    for a,b in wide:d.line((*xy[a],*xy[b]),fill=color,width=width)
                    for a,b in fine:d.line((*xy[a],*xy[b]),fill=color,width=1)
                    r=(width+3)//2
                    for a in main:
                        x,y=xy[a]
                        d.ellipse((x-r,y-r,x+r,y+r),fill=color)
            if t==0:im.save(path.with_suffix('.jpg'),quality=94,subsampling=0)
            frame=av.VideoFrame.from_image(im)
            frame.pts=t
            for packet in stream.encode(frame):dest.mux(packet)
        for packet in stream.encode():dest.mux(packet)
    with av.open(str(tmp)) as movie:
        s=movie.streams.video[0]
        if (s.width,s.height,s.average_rate,s.codec_context.name,sum(1 for p in movie.demux(s) if p.size))!=(W*6,H,fps,'h264',q['frames']):
            raise ValueError('视频时钟或编码复核失败')
    tmp.replace(path)

def process(record):
    fit=Path(record['输出文件'])
    out=fit.parent
    path=out/'skeleton'/(fit.stem+'.mp4')
    cache=path.with_suffix('.json')
    q=json.loads(Path(record['质量报告']).read_bytes())
    src=Path(record['源动画'])
    if (Path(q['source'])!=src or Path(q['output'])!=fit or digest(src)!=q['source_sha256'] or digest(fit)!=q['output_sha256']):
        raise ValueError("源或修复文件与本批次记录不符")
    key=[VERSION,q['source_sha256'],q['output_sha256'],q['take'],q['frames'],q['fps']]
    try:old=json.loads(cache.read_bytes())
    except (ValueError,OSError):old={}
    reused=(old.get('key')==key and path.is_file() and path.with_suffix('.jpg').is_file() and digest(path)==old.get('digest'))
    if not reused:
        video(q,path)
        cache.write_text(json.dumps(dict(key=key,digest=digest(path))),encoding='utf-8')
    return reused

def generate(out,workers):
    (out/'skeleton').mkdir(exist_ok=True)
    with (out/'清单.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    total=len(rows)
    errors=reused=0
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool,(out/'logs/skeleton.jsonl').open('a',encoding='utf-8') as log:
        jobs={pool.submit(process,r):r for r in rows if r['输出文件']}
        for i,f in enumerate(as_completed(jobs),1):
            msg=''
            try:reused+=int(f.result())
            except Exception as e:
                msg=repr(e)
                errors+=1
                if errors<5:print(jobs[f]['输出文件'],msg,flush=True)
            print(json.dumps(dict(output=jobs[f]['输出文件'],error=msg),ensure_ascii=False),file=log,flush=True)
            if i%200==0 or i==len(jobs):
                print(f'{i}/{total} | 复用 {reused} | 异常 {errors} | {time.monotonic()-start:.1f}s',flush=True)
    return errors+total-len(jobs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=10)
    args=p.parse_args()
    out=args.output.resolve(strict=True)
    with exclusive(out):
        errors=generate(out,args.workers)
    raise SystemExit(2 if errors else 0)
