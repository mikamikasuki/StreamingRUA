"""A bounded, minimally intrusive filter for a Stream-selected request set."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Choice:
    command: np.ndarray
    status: str
    keep: tuple
    value: float
    clearance: float
    original_clearance: float
    best_clearance: float


def filter_command(planner, t, history, y, base, *, reserve=0., pledge=()):
    """Filter a normalized base command in projected terminal coordinates.

    Clearance is measured in the planner's axis units. A failed certificate
    leaves the caller's command unchanged. The caller must enforce all other
    action constraints and revalidate before dispatch.
    """
    x=np.asarray(y,float)
    u=np.asarray(base,float)
    if (u.shape!=x.shape or not np.isfinite(u).all() or
        (abs(u)>1).any() or not np.isfinite(reserve) or reserve<0):
        raise ValueError("Invalid base command or reserve")
    decision=planner.plan(t,history,x,pledge)
    ids=decision.keep
    if not ids:
        return Choice(u.copy(),"no_certificate",ids,decision.value,-np.inf,-np.inf,-np.inf)
    idx=list(ids)
    lo=(planner.z[idx]-planner.w[idx]).max(0)-planner.q[t]
    hi=(planner.z[idx]+planner.w[idx]).min(0)+planner.q[t]
    b=planner.b[t]
    def clearance(v):
        post=x+b*v
        return float(np.minimum(post-lo,hi-post).min())
    old=clearance(u)
    best=np.clip(np.divide((lo+hi)*.5-x,b,out=np.zeros_like(x),where=b>0),-1,1)
    rho=clearance(best)
    if old>=reserve-1e-12:
        return Choice(u.copy(),"preserved",ids,decision.value,old,old,rho)
    if rho < -1e-10:
        return Choice(u.copy(),"no_certificate",ids,decision.value,old,old,rho)
    # Require the requested reserve when attainable, otherwise maximize slack.
    # Project the base onto the resulting feasible command box.
    level=min(reserve,max(0.,rho))
    lower=np.divide(lo+level-x,b,out=np.full_like(x,-np.inf),where=b>0)
    upper=np.divide(hi-level-x,b,out=np.full_like(x,np.inf),where=b>0)
    modified=np.clip(u,np.maximum(-1,lower),np.minimum(1,upper))
    return Choice(modified,"modified",ids,decision.value,clearance(modified),old,rho)
