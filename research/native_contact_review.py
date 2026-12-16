"""Offline contact feedback using internal torques only. No kinematic root actuator."""
from research.native_rigid_review import *
from rig_v2.native_contacts import pad_floor


class ContactPD:
    def __init__(self,preview=.09,reaction=.72,gain=2.5):
        self.preview,self.reaction,self.gain=preview,reaction,gain

    def prepare(self,m,poses,t,kp,kd):
        d=mj.MjData(m)
        self.mass=m.body_mass.sum()
        self.com=np.zeros((len(t),3))
        self.J=np.empty((3,m.nv))
        for j,q in enumerate(poses):
            d.qpos[:]=q
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            self.com[j]=d.subtree_com[1]
        self.t=t
        self.speed=np.gradient(self.com,t,axis=0)
        self.acc=np.gradient(self.speed,t,axis=0)
        kp*=self.gain
        kd[:]=np.minimum(kd*np.sqrt(self.gain),15.)
        self.damping=kd

    def initialize(self,m,d,i):
        if not self.preview:return
        z=np.searchsorted(self.t,self.t[i]+self.preview)
        z=min(len(self.t),max(i+2,z))
        u=self.t[i:z]-self.t[i]
        velocity=(u@(self.com[i:z]-self.com[i]))/(u@u)
        mj.mj_jacSubtreeCom(m,d,self.J,1)
        # Estimate initial linear momentum from a short least-squares COM fit.
        # Joint angular velocities remain those of the first sample interval.
        d.qvel[:3]+=velocity-self.J@d.qvel
        mj.mj_forward(m,d)

    def command(self,m,d,i,u,torque):
        if not self.reaction or not d.ncon:
            return torque
        mj.mj_jacSubtreeCom(m,d,self.J,1)
        ref=self.com[i]*(1-u)+self.com[i+1]*u
        error=ref-d.subtree_com[1]
        acc=self.acc[i]+65*error+12*(self.speed[i]-self.J@d.qvel)
        load=self.mass*(acc-m.opt.gravity)
        load[1]=np.clip(load[1],0.,2.2*9.81*self.mass)
        load[[0,2]]*=min(1.,.65*load[1]/max(1.e-6,np.linalg.norm(load[[0,2]])))
        # Distribute desired reaction only over live contacts. The ground
        # actually determines the reaction. Never apply the force to the root.
        for c in d.contact:
            j=m.geom_bodyid[c.geom2] or m.geom_bodyid[c.geom1]
            mj.mj_jac(m,d,self.J,None,c.pos,j)
            torque[6:]-=self.J[:,6:].T@load*(self.reaction/d.ncon)
        return torque


    def without_preview(self):
        return ContactPD(0.,self.reaction,self.gain)


def verify(path,prior,ref,gear):
    q=read_json(path)
    r=inspect(path,prior,ref,75.,ContactPD(.13,.55,3.5))
    # The base function returns src / previous / current under historical key names.
    src,prior_v,current=[r['versions'][k] for k in ('src','v7','v8')]
    r['versions']=dict(src=src,v8=prior_v,v9=current)
    r['gear']=r['sha256'] in gear
    r['refinement']=q['candidates'][0]['quality'].get('contact_refinement',{})
    frozen=read_json(prior/'rigid'/(r['name']+'.json'))
    if frozen['windows']!=[list(x) for x in r['windows']]:
        raise ValueError('Window drift '+r['name'])
    if abs(frozen['versions']['v8']['rigid']['p95']-prior_v['rigid']['legacy_p95'])>.01:
        raise ValueError('Legacy tracking drift '+r['name'])
    if r['gear']:
        for v in r['versions'].values():
            with stable.FbxFile(Path(v['path'])) as f:
                frames=np.asarray(f.sample_ticks(),dtype=np.int64)
                ticks=np.r_[(frames[:-1,None]+np.diff(frames)[:,None]*np.arange(4)//4).ravel(),frames[-1]]
                y=pad_floor(f,ref,ticks)[0]*1000
                v.update(pad=np.round(y[::4],3).tolist(),pad_min=float(y.min()),
                         pad_worst=float(y.argmin()/4),penetration=int((y<-.5).sum()))
    return r


def run():
    from concurrent.futures import ProcessPoolExecutor,as_completed
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('prior',type=Path)
    parser.add_argument('--jobs',type=int,default=8)
    args=parser.parse_args()
    folder=args.out/'rigid'
    folder.mkdir(exist_ok=True)
    paths=sorted((args.out/'qa').glob('*/quality.json'))
    gear=set(read_json(args.out/'legpad-sources.json'))
    first=read_json(paths[0])
    ref=Path(first['reference'])
    if file_hash(ref)!=first['reference_sha256']:raise ValueError('Reference mismatch')
    write_json(folder/'profile.json',dict(engine=mj.__version__,mass_kg=75,keys=KEYS,
               edges=BONES[1:]+[('Ball_'+s,'Foot_'+s) for s in 'LR'],reference=str(ref),**native_intent.profile(ref)[0]))
    failures=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks={pool.submit(verify,p,args.prior,ref,gear):p for p in paths}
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
