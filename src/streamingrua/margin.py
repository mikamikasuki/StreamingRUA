"""One observable post-command shock. Conditions on a fixed selected request set."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Margin:
    command: np.ndarray
    radius: float
    original: float
    feasible: bool

def choose_margin(y,b,remaining,lower,upper,original):
    """Maximize worst post-command clearance for a jointly compatible subset.

    y is the current projected terminal coordinate, b is available NOW.
    remaining is the total independent axis authority strictly after this action.
    The caller certifies pair compatibility for future branches, and must replan
    after a disturbance to turn continued viability into realized success.
    """
    x,g,r,l,h,u=(np.asarray(v,float) for v in (y,b,remaining,lower,upper,original))
    if (x.ndim!=1 or not len(x) or any(v.shape!=x.shape for v in (g,r,u)) or
        l.ndim!=2 or l.shape!=h.shape or l.shape[1]!=len(x) or len(l)==0 or
        (h<l).any() or (g<0).any() or (r<0).any() or (abs(u)>1+1e-9).any() or
        not all(np.isfinite(v).all() for v in (x,g,r,l,h,u))):
        raise ValueError('Invalid geometric control request')
    lo=l.max(0)-r;hi=h.min(0)+r
    # Nonzero components: project the center of the continuation box
    # on the current range, not the midpoint of their intersection.
    v=np.clip(np.divide((lo+hi)*.5-x,g,out=np.zeros_like(x),where=g>0),-1,1)
    def slack(w):
        q=x+g*w
        return float(np.minimum(q-lo,hi-q).min())
    rho=slack(v)
    return Margin(v,rho,slack(u),rho>=-1e-10)
