"""One message goes missing. Section 5 and Appendix D.

python messages.py            Fetch layouts with and without the group message
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from common import OUT, WORKERS, arm, layouts, np
from streamingrua import construct, visible_action
from message_layouts import generate, motion
import message_mpc as mpc
out=OUT/'messages'
methods=['wait','pursue','mean','center','mpc','direct','inner','repeat','idle_mean','idle_direct']
def case(k,i,drop):
    z,p,a=generate(k,i);r,v=motion(k,i)
    assert np.allclose(z,r+8*v)
    tick=int(np.where([len(set(col))==len(p) for col in a.T])[0][0])
    if drop:a[:,:tick]=0
    return r+8*v,p,a,tick
def action(mode,x,z,p,a,t,obs,store):
    ids=a[:,t]==obs;g=z[ids];pr=p[ids];pr=pr/pr.sum()
    if mode.startswith('idle_') and t==0:return np.zeros(3)
    if len(g)==1:y=g[0]
    elif mode=='wait':return np.zeros(3)
    elif mode=='pursue':y=g[pr.argmax()]
    elif mode in ('mean','idle_mean'):y=pr@g
    elif mode=='center':y=(g.max(0)+g.min(0))/2
    elif mode=='mpc':return mpc.choose(x,g,pr,a[ids],t,1.,.55)
    elif mode=='repeat':
        q=construct(x,g,pr,a[ids,t:],1.,.55)
        return visible_action(q,a[ids,t:],obs,0,x,1.)
    else:
        if 'plan' not in store:
            store['plan']=construct(x,z,p,a[:,t:],.9 if mode=='inner' else 1.,.55)
            store['start']=t
        s=store['start']
        return visible_action(store['plan'],a[:,s:],obs,t-s,x,1.)
    return np.clip(y-x,-1.,1.)
def run(job):
    k,i,drop=job;dest=out/f'{k}_{i}_{drop}.npz'
    if dest.exists():return
    e=arm('fetch')
    z,p,a,tick=case(k,i,drop);n=len(p);seed=130000+k*2000+i
    reset=lambda:e.reset(seed)
    step=e.step
    tr=np.zeros((len(methods),n,9,3));us=np.zeros((len(methods),n,8,3))
    ms=np.zeros((len(methods),n,8));wall=np.zeros((len(methods),n))
    origin=reset()
    def execute(m,j,at):
        x0=reset()
        if np.max(abs(x0-origin))>1e-7:raise ValueError(('reset mismatch',i,x0,origin))
        memo={};x=np.zeros(3);begin=time.perf_counter_ns()
        for t in range(8):
            st=time.perf_counter_ns()
            if t>=at:u=np.clip(z[j]-x,-1.,1.)
            else:u=action(methods[m],x,z,p,a,t,a[j,t],memo)
            now=time.perf_counter_ns()
            if not np.isfinite(u).all() or abs(u).max()>1+1e-9:raise ArithmeticError('command')
            x=step(u)
            if at==tick:
                tr[m,j,t+1]=x;us[m,j,t]=u;ms[m,j,t]=(now-st)*1e-6
            elif t<at:assert np.allclose(tr[m,j,t+1],x,atol=1e-6)
        if at==tick:wall[m,j]=(time.perf_counter_ns()-begin)*1e-6
        return np.max(abs(z[j]-x))
    for m in np.random.default_rng(i).permutation(len(methods)):
        for j in range(n):execute(m,j,tick)
    for t in range(tick):
        for label in set(a[:,t]):
            assert np.max(np.ptp(us[:,a[:,t]==label,t],axis=1))<1e-6
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,tr=tr,u=us,ms=ms,wall=wall)
    tmp.replace(dest)
if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(k,i,d) for i in layouts(0,512) for k in range(2) for d in range(2)]
    with ProcessPoolExecutor(WORKERS) as pool:list(pool.map(run,jobs))
    for d,label in enumerate(('Both messages','First message suppressed')):
        y=[]
        for k,i,q in jobs:
            if q==d:
                z,p,a,t=case(k,i,q);y.append((abs(np.load(out/f'{k}_{i}_{q}.npz')['tr'][:,:,-1]-z).max(-1)<=.55)@p)
        y=100*np.mean(y,axis=0);print(label,*(f'{n} {y[methods.index(m)]:.2f}%' for n,m in [('StreamingRUA','direct'),('mean pursuit','mean'),('MPC','mpc')]),sep='  ')
