"""Exact box motion on an observable history tree. No simulator access."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

@dataclass(frozen=True)
class Motion:
    path: np.ndarray
    keep: np.ndarray
    conflicts: np.ndarray
    value: float
    nodes: int

def independent(rel,weights):
    """Maximum-weight independent set by deletion and contraction on bitsets."""
    n=len(weights)
    masks=[sum(1<<int(j) for j in np.flatnonzero(row)) for row in rel]
    @lru_cache(None)
    def visit(s):
        if not s:return 0.,0
        i=max((j for j in range(n) if s>>j&1),key=lambda j:(s&masks[j]).bit_count())
        if not (s&masks[i]):return sum(weights[j] for j in range(n) if s>>j&1),s
        rest=s^(1<<i)
        u,keep=visit(rest&~masks[i]);u+=weights[i]
        v,skip=visit(rest)
        return (u,keep|(1<<i)) if u>=v else (v,skip)
    score,mask=visit((1<<n)-1)
    return np.array([j for j in range(n) if mask>>j&1],int),visit.cache_info().currsize

def construct(pos,targets,weights,labels,step,tol):
    """Each column identifies public history before a command, partitions refine.
    step is a scalar or T by D array of displacement bounds. tol broadcasts to n by D.
    path[i,t] is the desired absolute position after command t in scenario i.
    """
    x,z,p,a=map(np.asarray,(pos,targets,weights,labels))
    if (x.ndim!=1 or not len(x) or z.shape!=(len(p),len(x)) or p.ndim!=1 or not len(p)
        or a.ndim!=2 or a.shape[0]!=len(p) or not a.shape[1] or a.dtype.kind not in 'iu'
        or (p<0).any() or abs(p.sum()-1)>1e-9):raise ValueError('Invalid scenario dimensions or probabilities')
    b=np.broadcast_to(np.asarray(step,float),(a.shape[1],len(x)))
    w=np.broadcast_to(np.asarray(tol,float),z.shape)
    if (not all(np.isfinite(v).all() for v in (x,z,p,b,w)) or (b<0).any() or (w<0).any()):
        raise ValueError('Need nonnegative box radii and finite arrays')
    eq=a[:,None,:]==a[None,:,:]
    if (eq[:,:,1:]&~eq[:,:,:-1]).any():raise ValueError('History IDs cannot merge after branching')
    cum=b.cumsum(0);B=cum[-1]
    lo=np.maximum(z-w,x-B);hi=np.minimum(z+w,x+B)
    live=np.flatnonzero((lo<=hi+1e-12).all(1))
    dist=2*((~eq)@b)
    adj=(lo[:,None,:]-hi[None,:,:]>dist+1e-12).any(-1)
    adj=adj|adj.T
    np.fill_diagonal(adj,False)
    idx,nodes=independent(adj[np.ix_(live,live)],p[live]);ids=live[idx]
    keep=np.zeros(len(z),bool);keep[ids]=True
    if len(ids):
        shared=(eq[:,ids,:,None]*b).cumsum(2)
        distance=np.maximum(B+cum-2*shared,0.)
        floor=np.maximum(x-cum,(lo[ids,None,:]-distance).max(1))
        ceil=np.minimum(x+cum,(hi[ids,None,:]+distance).min(1))
        path=(floor+ceil)/2
    else:path=np.broadcast_to(x,(len(p),len(cum),len(x))).copy()
    return Motion(path,keep,adj,float(p[keep].sum()),nodes)

def visible_action(solution,labels,history,t,pos,step):
    """Look up the first matching branch. Alternative future reports remain hidden."""
    ids=np.flatnonzero(np.asarray(labels)[:,t]==history)
    if not len(ids):raise ValueError('Unknown public history')
    size=np.broadcast_to(np.asarray(step,float),solution.path.shape[1:])[t]
    delta=solution.path[ids[0],t]-pos
    return np.clip(np.divide(delta,size,out=np.zeros_like(delta),where=size>0),-1,1)
