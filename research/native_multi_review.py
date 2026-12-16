"""Matched validation for the native multi-contact pass, against frozen 09 files."""
from .native_contact_review import ContactPD
from .native_rigid_review import *
from rig_v2.native_contacts import pad_floor


def sample_contact(path,ref,skin,equipment):
    with stable.FbxFile(path) as f:
        frames=np.asarray(f.sample_ticks(),dtype=np.int64)
        ticks=np.r_[(frames[:-1,None]+np.diff(frames)[:,None]*np.arange(4)//4).ravel(),frames[-1]]
        rig=native.source_rig(f)
        world=native.sample(f,f.stack,rig,ticks)
        shoes={}
        for side in "LR":
            subset=[]
            for groups,total in skin:
                chosen=[g for g in groups if "_"+side+"_" in g[0]]
                if not chosen:continue
                weight=np.zeros_like(total)
                for _,_,ids,p,_ in chosen:weight[ids]+=p[:,3]
                subset.append((chosen,weight))
            shoes[side]=stable.skin_floor(f,rig,world,ticks,subset)*1000
        pad=pad_floor(f,ref,ticks)[0]*1000 if equipment else None
        return shoes,pad,world[:,rig.ids["Hips"],:3,3]


def verify(path,prior,ref,gear):
    q=read_json(path)
    r=inspect(path,prior,ref,75.,ContactPD(.13,.55,3.5))
    src,prior_v,current=[r['versions'][k] for k in ('src','v7','v8')]
    r['versions']=dict(src=src,v9=prior_v,v10=current)
    r['gear']=r['sha256'] in gear
    r['ik']=q['candidates'][0]['quality'].get('multi_contact_ik',dict(applied=False,reason="无初始解"))
    frozen=read_json(prior/'rigid'/(r['name']+'.json'))
    if frozen['windows']!=[list(x) for x in r['windows']]:
        raise ValueError('Window drift '+r['name'])
    if abs(frozen['versions']['v9']['rigid']['p95']-prior_v['rigid']['p95'])>.01:
        raise ValueError('Controller drift '+r['name'])
    stat=ref.stat()
    skin=stable.reference_profile(str(ref),stat.st_size,stat.st_mtime_ns)[-1]
    spans=r["ik"].get("spans",[])
    # Evaluate the same times on all FBX files, including rejected proposals.
    # Measure the actual deformed mesh instead of the sole proxy used by IK.
    if r['gear'] or spans:
        observed={}
        for key,v in r['versions'].items():
            shoes,pad,hip=sample_contact(Path(v['path']),ref,skin,r["gear"])
            observed[key]=(shoes,pad,hip)
            v.update(mesh={s:np.round(h[::4],3).tolist() for s,h in shoes.items()})
            if pad is not None:
                v.update(pad=np.round(pad[::4],3).tolist(),pad_min=float(pad.min()),
                         pad_worst=float(pad.argmin()/4),penetration=int((pad<-.5).sum()))
        r['hips_max']=float(np.max(np.linalg.norm(observed['v9'][2]-observed['v10'][2],axis=1))*1000)
        r['shoe_regressions']=sum(int(np.count_nonzero(observed['v10'][0][s]<np.minimum(-.5,observed['v9'][0][s]-.05))) for s in "LR")
        r['shoe_samples']=2*len(observed['v9'][2])
        for span in spans:
            s,a,b=span["side"],span["start"],span["stop"]
            bearing=observed['v9'][1][a:b]<=3 if r["gear"] else np.zeros(b-a,bool)
            span['overlap']=int(bearing.sum())
            for key,(shoes,pad,hip) in observed.items():
                y=shoes[s][a:b]
                span[key]=dict(gap=float(abs(y).mean()),maximum=float(abs(y).max()),minimum=float(y.min()),
                               overlap=float(abs(y[bearing]).mean()) if bearing.any() else None)
    return r

def when_ready(path,prior,ref,gear,signature):
    import time
    deadline=time.monotonic()+900
    while time.monotonic()<deadline:
        if path.is_file():
            try:
                q=read_json(path)
                if (not signature or signature==q.get("batch_signature")) and q.get("output") and Path(q["output"]).is_file():
                    break
            except (ValueError,OSError):
                pass
        time.sleep(2)
    else:
        raise ValueError("Missing batch output")
    return verify(path,prior,ref,gear)


def run():
    from concurrent.futures import ProcessPoolExecutor,as_completed
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--signature',help='Wait for QA records from this specific running batch')
    args=parser.parse_args()
    folder=args.out/'rigid'
    folder.mkdir(exist_ok=True)
    paths=[args.out/'qa'/p.parent.name/'quality.json' for p in sorted((args.prior/'qa').glob('*/quality.json'))]
    gear=set(read_json(args.out/'legpad-sources.json'))
    first=read_json(args.prior/'qa'/paths[0].parent.name/'quality.json')
    ref=Path(first['reference'])
    if file_hash(ref)!=first['reference_sha256']:raise ValueError('Reference mismatch')
    write_json(folder/'profile.json',dict(engine=mj.__version__,mass_kg=75,keys=KEYS,
               edges=BONES[1:]+[('Ball_'+s,'Foot_'+s) for s in 'LR'],reference=str(ref),**native_intent.profile(ref)[0]))
    failures=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks={pool.submit(when_ready,p,args.prior,ref,gear,args.signature):p for p in paths}
        for i,future in enumerate(as_completed(tasks),1):
            try:
                r=future.result()
                write_json(folder/(r['name']+'.json'),r)
            except Exception as exc:
                print(tasks[future],str(exc),flush=True)
                failures.append(tasks[future].parent.name)
            if i%20==0 or i==len(tasks): print(i,len(tasks),flush=True)
    if failures:raise ValueError(failures)


if __name__=='__main__':
    run()


