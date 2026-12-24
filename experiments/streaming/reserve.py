"""What a reserve buys on moving fixtures. Appendix E, Figure 4C.

python reserve.py panda
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from common import OUT, WORKERS, arm as make_arm, layouts, np
from streamingrua import Stream
from fixture import model
from fixture_layouts import generate
dst=OUT/'reserve'
modes=[0.,.04,.08,.12,.15,.17,.19,.22,.25,.30,.36,.45,.55]
def trial(job):
    arm,i=job
    file=dst/f'{arm}_{i}.npz'
    if file.exists():return
    z,p,a=generate(i)
    m=model(arm); e=make_arm(arm);seed=300000+i
    reset=lambda:e.reset(seed)
    step=e.step
    orig=reset()
    rng=np.random.default_rng(seed)
    # A fixture undergoes unannounced small translations after every command.
    eps=.17
    w=rng.choice([-1.,1.],(8,3))*eps
    d=np.vstack((np.zeros(3),w.cumsum(0)))
    shape=(len(modes),len(p),8)
    tr=np.zeros((*shape,3));cmd=np.zeros_like(tr);ms=np.zeros(shape)
    mass=np.full(shape,np.nan);mask=np.zeros(shape,int)
    for j in rng.permutation(len(modes)):
        mode=modes[j]
        for h in range(len(p)):
            assert abs(reset()-orig).max()<1e-6
            x=np.zeros(3);memo={};pledge=()
            for t in range(8):
                now=time.perf_counter_ns()
                hist=cmd[j,h,:t];obs=a[h,t];ix=a[:,t]==obs
                if not t:solver=Stream(z,p,a,m.gain,.55,mode)
                sol=solver.plan(t,obs,m.project(x,hist)-d[t],pledge)
                if not t:pledge=sol.keep
                u=sol.command;mass[j,h,t]=sol.value;mask[j,h,t]=sum(1<<k for k in sol.keep)
                ms[j,h,t]=(time.perf_counter_ns()-now)/1e6
                assert np.isfinite(u).all() and abs(u).max()<=1+1e-9
                x=step(u)
                tr[j,h,t]=x;cmd[j,h,t]=u
    for t in range(8):
        for v in set(a[:,t]):assert np.ptp(cmd[:,a[:,t]==v,t],axis=1).max()<1e-6
    tmp=file.with_suffix('.part.npz')
    np.savez_compressed(tmp,z=z,p=p,a=a,d=d,tr=tr,cmd=cmd,ms=ms,mass=mass,mask=mask,modes=modes)
    tmp.replace(file)
if __name__=='__main__':
    dst.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(trial,[(sys.argv[1],i) for i in layouts(730000,256)]))
