"""Where does one motion stop serving two requests? Section 4, Figure 2.

python boundary.py run ARM     one of fetch meta panda ur5e iiwa kinova3 jaco
python boundary.py probe ARM   measure the response of an arm to single commands

Before the report the arm aims midway between the two requests, so a failure
past the predicted boundary is physical.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from common import DATA, OUT, WORKERS, arm, layouts, np, probe as load_probe
from streamingrua import Pulse
OUT=OUT/'boundary'
H=.55                                   # terminal tolerance per axis, nominal steps
LEFT=(1,2,3,4);SHARED=(2,4,6)           # commands after / before the report
LOAD=np.round(np.arange(.55,1.46,.1),2) # normalized load, avoids 1 exactly
def probe(name):
    e=arm(name)
    def trace(seed,u):
        e.reset(seed);return [e.step(u if j==0 else np.zeros(3)) for j in range(12)]
    r=np.array([[trace(i,u) for u in np.r_[np.eye(3),-np.eye(3),np.zeros((1,3))]] for i in range(190000,190004)])
    K=((r[:,:3]-r[:,3:6])*.5).mean(0).transpose(1,2,0)
    OUT.mkdir(parents=True,exist_ok=True);np.savez(OUT/f'probe_{name}.npz',r=r,K=K,drift=r[:,-1].mean(0))
def geometry(seed,Q):
    """Unit max-norm direction, centre offset, and separation for each load."""
    g=np.random.default_rng(seed);n=g.normal(size=3);n/=abs(n).max()
    c=g.uniform(-.5,.5,3)
    s=((2*H+2*LOAD[:,None]*Q)/np.maximum(abs(n),1e-12)).min(1)
    return n,c,s
def job(a):
    name,seed=a;path=OUT/name/f'{seed}.npz'
    if path.exists():return
    f=load_probe(name);e=arm(name);m=len(LOAD)
    err=np.zeros((len(LEFT),len(SHARED),2,m,2));cap=np.zeros((len(LEFT),len(SHARED),2,3))
    sep=np.zeros((len(LEFT),len(SHARED),m));Qs=np.zeros((len(LEFT),3))
    for i,r in enumerate(LEFT):
        Q=np.diagonal(f['K'],axis1=1,axis2=2)[:r].sum(0);Qs[i]=Q
        n,c,s=geometry(seed,Q)
        for j,tau in enumerate(SHARED):
            T=r+tau;P=Pulse(f['K'],f['drift'],T);sep[i,j]=s
            mid=c+P.bias[-1]
            def roll(first,after):
                e.reset(seed);x=np.zeros(3);us=[]
                for t in range(T):
                    g=(first if t<tau else after)
                    u=g if isinstance(g,tuple) else P.correct(x,np.array(us).reshape(-1,3),g)
                    if isinstance(u,tuple):u=np.array(u,float)
                    x=e.step(u);us.append(u)
                return x
            for l in range(m):
                for b,sg in enumerate((1,-1)):
                    z=mid+sg*s[l]*n/2
                    err[i,j,0,l,b]=abs(roll(mid,z)-z).max()   # one motion, report after tau
                    err[i,j,1,l,b]=abs(roll(z,z)-z).max()     # request known from the start
            full=tuple(np.sign(n));neg=tuple(-np.sign(n))
            for w,first in enumerate((mid,mid+1.5*n)):       # centred, or committed 1.5 steps toward one request
                cap[i,j,w]=abs(roll(first,full)-roll(first,neg))
    n,c,_=geometry(seed,Qs[0])
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,err=err,cap=cap,sep=sep,Q=Qs,n=n,c=c);tmp.replace(path)
if __name__=='__main__':
    mode,name=sys.argv[1:3];t=time.time()
    if mode=='probe':probe(name)
    else:
        with ProcessPoolExecutor(WORKERS) as pool:
            list(pool.map(job,[(name,s) for s in layouts(810000,64)]))
    print(mode,name,round(time.time()-t,1),'s',flush=True)
