"""Two-candidate correction benchmark using public Fetch observations only."""
import numpy as np
from .fetch_policy import action

PREFIXES=("wait","run","stage","bisect","short","alternate")
TASK="FetchPush-v4"

def reset_pair(env,seed):
    # Two independent draws of the native target. Keep only the first scene.
    g1=env.reset(seed=seed+5000000)[0]["desired_goal"].copy()
    obs=env.reset(seed=seed)[0]
    return obs["observation"].copy(),np.stack((obs["desired_goal"],g1))

def features(state,goals,delay):
    x=state[3:5]
    d=goals[:,:2]-x
    norms=np.linalg.norm(d,axis=1)
    u=d/np.maximum(norms[:,None],1e-12)
    grip=state[:2]-x
    return np.r_[delay,grip,d.ravel(),norms,u[0]@u[1],u@grip,np.linalg.norm(grip),
                 np.linalg.norm(goals[1,:2]-goals[0,:2]),u.ravel(),np.max(abs(d),axis=1)]

def command(state,goals,mode,t,report,memory):
    if report is not None:
        # Reinitialize on reversal or when taking over from a different skill.
        if "confirmed" not in memory:
            if (mode!="run" or report!=0) and (mode!="alternate" or report!=1):
                memory.clear()
            memory["confirmed"]=True
        goal=goals[report]
    elif mode=="wait":
        return np.zeros(4,dtype=np.float32)
    elif mode in ("stage","bisect"):
        x=state[3:6]
        v=goals[:,:2]-x[:2]
        v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
        target=x+np.r_[-.065*(v[0] if mode=="stage" else v.mean(axis=0)),.060]
        return np.r_[np.clip(20*(target-state[:3]),-1,1),0].astype(np.float32)
    elif mode=="short" and t>=8:
        return np.zeros(4,dtype=np.float32)
    elif mode in ("run","short","alternate"):
        goal=goals[int(mode=="alternate")]
    else:
        raise ValueError(mode)
    return action({"observation":state,"desired_goal":goal},TASK,"replan",memory)

def episode(env,seed,mode,delay,member,trace=False):
    """Use an external endpoint grade. Native rewards and success indicators never reach the policy."""
    state,goals=reset_pair(env,seed)
    memory={}; records=[]; start=state[3:6].copy()
    for i in range(50):
        report=member if i>=delay else None
        if i==delay:at_report=state[3:6].copy()
        u=command(state,goals,mode,i,report,memory)
        if trace:records.append((i,report,state[:6].tolist(),u.tolist()))
        obs,_,terminated,truncated,_=env.step(u)
        state=obs["observation"]
        if (terminated or truncated) and i!=49:raise RuntimeError("Unexpected horizon")
    error=float(np.linalg.norm(obs["achieved_goal"]-goals[member]))
    return int(error<.05),error,float(np.linalg.norm(at_report-start)),records
