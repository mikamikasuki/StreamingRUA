"""Five controllers and their variants on the same layouts. Section 5, Figure 3.

python fixture.py panda|fetch
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from common import OUT, WORKERS, arm as make_arm, layouts, np, probe
from streamingrua import Pulse, construct
from fixture_layouts import generate
import rolling_mpc
out=OUT/'fixture'
names=['legacy','mean','center','oldprefix','direct','treeMPC','repeat','gate','idle','fixed7','random','wait']
models={}
def model(robot):
    if robot not in models:
        f=probe(robot)
        models[robot]=Pulse(f['K'],f['drift'],8)
    return models[robot]

def select(mode,x,us,obs,z,p,a,m,memo):
    t=len(us);ix=(a[:,t]==obs);g=z[ix];pr=p[ix];pr/=pr.sum()
    if mode=='legacy':
        if len(g)==1:return np.clip(g[0]-x,-1,1)
        if not t:memo['plan']=construct(x,z,p,a,1.,.55)
        return np.clip(memo['plan'].path[ix,t][0]-x,-1,1)
    y=m.project(x,us)
    if len(g)==1:target=g[0]
    elif mode=='wait':return np.zeros(3)
    elif mode=='mean':target=pr@g
    elif mode=='center':target=(g.max(0)+g.min(0))/2
    elif mode=='oldprefix':
        if not t:memo['plan']=construct(x,z,p,a,1.,.55)
        return np.clip(memo['plan'].path[ix,t][0]-x,-1,1)
    elif mode=='treeMPC':
        return rolling_mpc.choose(y,g,pr,a[ix,t:],m.gain[t:],.55)[0]
    elif mode=='repeat':
        target=construct(y,g,pr,a[ix,t:],m.gain[t:],.55).path[0,0]
    else:
        if mode=='idle' and not t:return np.zeros(3)
        if 'plan' not in memo:
            memo['plan']=construct(y,z,p,a[:,t:],m.gain[t:],.55)
            memo['start']=t
        target=memo['plan'].path[ix,t-memo['start']][0]
    return np.clip((target-y)/m.gain[t],-1.,1.)

def route(name,z,p,a,m,tick,seed):
    if name=='gate':
        # Is the mean target already a feasible shared inspection point?
        # Sufficient for full coverage if reached at identity, in the nominal model.
        c=p@z
        if np.all(abs(z-c)<=m.gain[tick:].sum(0)+.55) and np.all(abs(c-m.bias[-1])<=m.gain[:tick].sum(0)):
            return 'mean' if (a[:,:tick]==a[0,:tick]).all() else 'direct'
        return 'direct'
    if name=='fixed7':return 'direct' if tick==7 else 'mean'
    if name=='random':return 'direct' if np.random.default_rng(50000+seed).random()<.25 else 'mean'
    return name

def run(job):
    robot,i=job;path=out/f'{robot}_{i:04}.npz'
    if path.exists():return
    m=model(robot);z,p,a=generate(i);e=make_arm(robot);n=len(p);seed=220000+i
    tick=next(t for t,row in enumerate(a.T) if len(set(row))==len(p))
    reset=lambda:e.reset(seed)
    step=e.step
    ref=reset();shape=(len(names),n,8);tr=np.zeros((*shape,3));cmd=np.zeros_like(tr)
    ms=np.zeros(shape);wall=np.zeros(shape[:2]);called=[]
    # Fixed and random policy outcomes are exact mixtures of already executed branches.
    for j in np.random.default_rng(i).permutation(len(names)):
        name=names[j]
        if name in ('fixed7','random'):continue
        for h in range(n):
            assert abs(reset()-ref).max()<1e-6
            x=np.zeros(3);memo={};begin=time.perf_counter_ns()
            for t in range(8):
                now=time.perf_counter_ns()
                if not t:mode=route(name,z,p,a,m,tick,i)
                u=select(mode,x,cmd[j,h,:t],a[h,t],z,p,a,m,memo)
                ms[j,h,t]=(time.perf_counter_ns()-now)/1e6
                assert abs(u).max()<=1+1e-10
                x=step(u);tr[j,h,t]=x;cmd[j,h,t]=u
            wall[j,h]=(time.perf_counter_ns()-begin)/1e6
    for j in [9,10]:
        b=names.index(route(names[j],z,p,a,m,tick,i))
        for value in [tr,cmd,ms,wall]:value[j]=value[b]
    for t in range(tick):
        for label in np.unique(a[:,t]):
            assert np.max(np.ptp(cmd[:,a[:,t]==label,t],axis=1))<1e-6
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,tr=tr,u=cmd,ms=ms,wall=wall,p=p,z=z,tick=tick,a=a)
    tmp.replace(path)

if __name__=='__main__':
    name=sys.argv[1];out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(run,[(name,i) for i in layouts(0,512)]))
    files=sorted(out.glob(f'{name}_*.npz'));y=[]
    for f in files:
        d=np.load(f);y.append((abs(d['tr'][:,:,-1]-d['z']).max(-1)<=.55)@d['p'])
    for label,k in [('StreamingRUA','direct'),('Rolling MPC','treeMPC'),('Mean pursuit','mean'),('Centering','center'),('Waiting','wait')]:
        print(f"{label:14}{100*np.mean(y,axis=0)[names.index(k)]:6.2f}%  {len(files)} layouts")
