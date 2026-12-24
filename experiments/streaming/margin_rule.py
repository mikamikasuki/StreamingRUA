"""Give the largest-margin rule to rolling MPC, with and without a jump of the targets. Section 5.

python margin_rule.py panda|fetch
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from common import OUT, WORKERS, arm as make_arm, layouts, np
from streamingrua import choose_margin
from fixture import model, select
from fixture_layouts import generate
import rolling_mpc
dout=OUT/'margin_rule'
options=['direct','treeMPC','direct+','treeMPC+','mean','center','direct_last','treeMPC_last','direct_fix','treeMPC_fix']
def command(name,x,hist,z,p,a,t,obs,m,memo):
    ix=a[:,t]==obs;g=z[ix];pr=p[ix];pr/=pr.sum()
    if len(g)==1:return m.correct(x,hist,g[0]),np.nan
    if name in ('mean','center'):return select(name,x,hist,obs,z,p,a,m,memo),np.nan
    y=m.project(x,hist);b=m.gain[t]
    if name.startswith('direct'):
        if 'plan' not in memo:memo['plan']=m.make_plan(x,z,p,a,.55)
        s=memo['plan']
        u=np.clip((s.path[ix,t][0]-y)/np.maximum(b,1e-12),-1.,1.)
        chosen=s.keep[ix]
    else:
        u,v,chosen=rolling_mpc.choose(y,g,pr,a[ix,t:],m.gain[t:],.55)
    if name.endswith('_fix') and t>=2:
        # Use the *same* posterior-mean tracking rule after the first two commands.
        return m.correct(x,hist,pr@g),np.nan
    if not chosen.any():return u,np.nan
    rem=m.gain[t+1:].sum(0)
    q=choose_margin(y,b,rem,g[chosen]-.55,g[chosen]+.55,u)
    islast=len(np.unique(a[ix,t+1]))==len(g) if t+1<a.shape[1] else False
    change=name.endswith('+') or (name.endswith('_last') and islast)
    return (q.command,q.radius) if change and q.feasible else (u,q.original)
def runshock(job):
    arm,i=job;path=dout/f'{arm}_{i:05}.npz'
    if path.exists():return
    e=make_arm(arm);m=model(arm)
    z,p,a=generate(i);n=len(p)
    tick=next(t for t,row in enumerate(a.T) if len(set(row))==n)
    seed=310000+i;shift=np.random.default_rng(424200+i).choice([-1.,1.],3)*.25
    reset=lambda:e.reset(seed)
    step=e.step
    ref=reset();shape=(len(options),2,n,8)
    tr=np.zeros((*shape,3));cmd=np.zeros_like(tr);ms=np.zeros(shape);margin=np.full(shape,np.nan)
    for j in np.random.default_rng(i).permutation(len(options)):
        for h in range(n):
            for d in range(2 if j<8 else 1):
                assert np.max(abs(reset()-ref))<1e-6
                x=np.zeros(3);memo={}
                for t in range(8):
                    now=time.perf_counter_ns()
                    u,rho=command(options[j],x,cmd[j,d,h,:t],z+shift if d and t>=tick else z,p,a,t,a[h,t],m,memo)
                    ms[j,d,h,t]=(time.perf_counter_ns()-now)/1e6
                    assert abs(u).max()<=1+1e-9
                    x=step(u)
                    tr[j,d,h,t]=x;cmd[j,d,h,t]=u;margin[j,d,h,t]=rho
    assert abs(cmd[:8,0,:,:tick]-cmd[:8,1,:,:tick]).max()<1e-8
    assert abs(cmd[0,0,:,0]-cmd[1,0,:,0]).max()<1e-8
    tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,tr=tr,u=cmd,ms=ms,margin=margin,z=z,shift=shift,a=a,p=p,tick=tick)
    tmp.replace(path)
if __name__=='__main__':
    arm=sys.argv[1];dout.mkdir(parents=True,exist_ok=True);y=[]
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(runshock,[(arm,i) for i in layouts(10000,256)]))
    for f in sorted(dout.glob(f'{arm}_*.npz')):
        d=np.load(f);goal=np.stack([d['z'],d['z']+d['shift']])[None]
        y.append((abs(d['tr'][:,:,:,-1]-goal).max(-1)<=.55)@d['p'])
    y=100*np.mean(y,axis=0)
    for j,label in [(1,'Rolling MPC'),(3,'Rolling MPC + rule'),(0,'StreamingRUA')]:
        print(f'{label:20} unchanged {y[j,0]:6.2f}%  targets jump {y[j,1]:6.2f}%')
