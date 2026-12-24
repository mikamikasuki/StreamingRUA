"""Terminal-coordinate feedback using causal impulse response measurements."""
import numpy as np
from .box import construct

class Pulse:
    def __init__(self,K,drift,T):
        # K[k-1] is Cartesian displacement k samples after a single normalized input.
        self.K=np.asarray(K,float)[:T];self.T=T
        self.bias=np.vstack([np.zeros(self.K.shape[1]),np.asarray(drift)[:T]])
        self.gain=np.diagonal(self.K[::-1],axis1=1,axis2=2).copy()
        if len(self.gain)!=T or (self.gain<=0).any():raise ValueError('Need positive diagonal authority')
        self.tail=[self.K[T-t:T][::-1]-self.K[:t][::-1] for t in range(T)]

    def project(self,x,commands):
        t=len(commands)
        y=x+(self.bias[-1]-self.bias[t])
        if t:y=y+np.einsum('ijk,ik->j',self.tail[t],commands)
        return y

    def make_plan(self,x,z,p,a,tol):
        return construct(self.project(x,[]),z,p,a,self.gain,tol)

    def correct(self,x,commands,target):
        y=self.project(x,commands);t=len(commands)
        return np.clip((target-y)/self.gain[t],-1.,1.)
