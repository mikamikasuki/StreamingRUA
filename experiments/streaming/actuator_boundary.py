"""The boundary on an actuator weaker than its model. The controller knows only nominal gains."""
from common import OUT,layouts,np
from actuator import layout,Simulator
H=.08;LEFT=(4,8,12,16);LOAD=np.round(np.arange(.35,1.46,.1),2)
def roll(s,tau,first,after):
    sim=Simulator(s,0);x=np.zeros(3);g=s['gain']
    for t in range(36):
        a=first if t<tau else after
        u=np.array(a[1]) if isinstance(a,tuple) else np.clip((a-x)/g[t],-1,1)
        x=sim.step(u)
    return x
def one(seed):
    s=layout(seed);r=np.random.default_rng(900000000+seed);n=r.normal(size=3);n/=abs(n).max();c=r.uniform(-.1,.1,3)
    err=np.zeros((4,2,len(LOAD),2));cap=np.zeros((4,3));Q=np.zeros((4,3));sep=np.zeros((4,len(LOAD)))
    for i,left in enumerate(LEFT):
        tau=36-left;Q[i]=s['gain'][tau:].sum(0);sep[i]=((2*H+2*LOAD[:,None]*Q[i])/abs(n)).min(1)
        cap[i]=abs(roll(s,tau,c,('u',np.sign(n)))-roll(s,tau,c,('u',-np.sign(n))))
        for l,v in enumerate(sep[i]):
            for b,sg in enumerate((1,-1)):
                z=c+sg*v*n/2
                err[i,0,l,b]=abs(roll(s,tau,c,z)-z).max();err[i,1,l,b]=abs(roll(s,0,c,z)-z).max()
    return err,cap,Q,sep,n
if __name__=='__main__':
    R=[one(i) for i in layouts(820000,256)]
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/'boundary_actuator.npz',**{k:np.stack([x[j] for x in R]) for j,k in enumerate(['err','cap','Q','sep','n'])})
