"""Incremental robust request selection."""
from functools import lru_cache
from typing import NamedTuple
import numpy as np

class Decision(NamedTuple):
    command: np.ndarray
    keep: tuple
    value: float
    clearance: float
    new_nodes: int

class Stream:
    """Prepare before motion. Call plan(t, history_id, projected_position) after sensing.
    Each public history ID uniquely identifies the accumulated reports at that tick.
    For an unanticipated target change use move. For new priors or tree rebuild.
    """
    def __init__(self, targets, weights, labels, gain, tol, noise=0., cache=65536):
        z,p,a=np.array(targets,float),np.array(weights,float),np.array(labels)
        if z.ndim!=2 or not z.size or a.ndim!=2 or not a.shape[1] or a.dtype.kind not in 'iu':
            raise ValueError('Invalid request or history array')
        n,d=z.shape
        if a.shape[0]!=n or p.shape!=(n,) or (p<=0).any() or abs(p.sum()-1)>1e-9:
            raise ValueError('Use positive normalized weights')
        shape=(a.shape[1],d)
        b,e=[np.broadcast_to(np.asarray(v,float),shape).copy() for v in (gain,noise)]
        w=np.broadcast_to(np.asarray(tol,float),z.shape).copy()
        if any(not np.isfinite(v).all() for v in (z,p,b,e,w)) or any((v<0).any() for v in (b,e,w)):
            raise ValueError('Invalid radii or nonfinite values')
        eq=a[:,None,:]==a[None,:,:]
        if (eq[:,:,1:]&~eq[:,:,:-1]).any():raise ValueError('History IDs must refine')
        self.z,self.p,self.a,self.b,self.w=z,p,a,b,w
        self.R=(b-e)[::-1].cumsum(0)[::-1]
        self.q=self.R-b
        self.last=eq.sum(2)-1
        self.static=bool((np.diff(self.q,axis=0)<=0).all())
        self.start=None
        self.edges=[0]*n
        self.valid=np.zeros(n,bool)
        self.cache=cache
        self._graph(0)

    def _graph(self,t):
        self.start=t
        self.bound=np.minimum.accumulate(self.q[t:],axis=0)[np.maximum(0,self.last-t)]
        self.bound[self.last<t]=np.inf
        rel=(abs(self.z[:,None]-self.z)-self.w[:,None]-self.w>2*self.bound+1e-12).any(2)
        self.valid=~np.diag(rel)
        self.edges=[sum(1<<int(j) for j in np.flatnonzero(row)) for row in rel]
        self._reset()

    def _reset(self):
        edges,p=self.edges,self.p.tolist()
        @lru_cache(self.cache)
        def solve(mask):
            if not mask:return 0.,0
            m=mask;deg=-1
            while m:
                j=(m&-m).bit_length()-1
                k=(edges[j]&mask).bit_count()
                if k>deg:deg=k;i=j
                m&=m-1
            if not deg:return sum(p[j] for j in range(len(p)) if mask>>j&1),mask
            r=mask^(1<<i)
            v,s=solve(r&~edges[i])
            u,h=solve(r)
            return (v+p[i],s|(1<<i)) if v+p[i]>=u else (u,h)
        self.solve=solve

    def move(self,i,target):
        """Amend one terminal target. Reuse cache when the neighborhood survives."""
        z=np.asarray(target,float)
        if z.shape!=self.z.shape[1:] or not np.isfinite(z).all() or not 0<=i<len(self.p):
            raise ValueError('Invalid target update')
        i=int(i)
        self.z[i]=z
        row=(abs(self.z-z)-self.w-self.w[i]>2*self.bound[i]+1e-12).any(1)
        # A changed neighborhood invalidates the subset cache. If unchanged, all
        # graph subproblems survive. Root reach is tested online in either case.
        adj=sum(1<<int(j) for j in np.flatnonzero(row))
        if adj!=self.edges[i]:
            for j in range(len(row)):
                if row[j]:self.edges[j]|=1<<i
                else:self.edges[j]&=~(1<<i)
            self.edges[i]=adj
            self._reset()

    def plan(self,t,history,y,pledge=()):
        x=np.asarray(y,float)
        if not 0<=t<len(self.b) or x.shape!=self.z.shape[1:] or not np.isfinite(x).all():
            raise ValueError('Invalid clock or position')
        if not self.static and self.start!=t:self._graph(t)
        group=self.a[:,t]==history
        if not group.any():raise ValueError('Unknown public history')
        live=group & self.valid & (abs(self.z-x)<=self.w+self.R[t]+1e-12).all(1)
        mask=sum(1<<int(j) for j in np.flatnonzero(live))
        before=self.solve.cache_info().misses
        fixed=sum(1<<int(j) for j in set(pledge) if group[j])
        if fixed and (fixed & mask)==fixed and all(not (self.edges[j]&fixed) for j in pledge if group[j]):
            s=fixed
            val=sum(self.p[j] for j in set(pledge) if group[j])
        else:
            val,s=self.solve(mask)
        ids=tuple(j for j in range(len(self.p)) if s>>j&1)
        if ids:
            idx=list(ids)
            lo=(self.z[idx]-self.w[idx]).max(0)-self.q[t]
            hi=(self.z[idx]+self.w[idx]).min(0)+self.q[t]
            aim=(lo+hi)*.5
        else:
            aim=self.p[group]@self.z[group]/self.p[group].sum()
        b=self.b[t]
        u=np.clip(np.divide(aim-x,b,out=np.zeros_like(x),where=b>0),-1,1)
        r=float(np.minimum(x+b*u-lo,hi-x-b*u).min()) if ids else -np.inf
        return Decision(u,ids,val/self.p[group].sum(),r,self.solve.cache_info().misses-before)
