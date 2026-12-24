"""Native Fetch feedback policies, no timing interventions."""
import numpy as np

def action(obs, task, policy, memory):
    o=obs['observation']; goal=obs['desired_goal']; grip=o[:3]
    if task=='FetchReach-v4':
        delta=goal-grip
        gain=12 if policy=='gentle' else 20
    else:
        obj=o[3:6]
        direction=goal[:2]-obj[:2]
        direction=direction/max(np.linalg.norm(direction),1e-9)
        if policy=='replan':
            distance=np.linalg.norm(goal[:2]-obj[:2])
            if distance<.035:
                return np.zeros(4,dtype=np.float32)
            rel=grip[:2]-obj[:2]
            along=np.dot(rel,direction)
            lateral=np.linalg.norm(rel-along*direction)
            phase=memory.get('phase',0)
            if phase==2 and (along>-.015 or lateral>.045):
                phase=0
            behind=obj[:2]-.065*direction
            if phase==0 and np.linalg.norm(grip[:2]-behind)<.028:
                phase=1
            if phase==1 and abs(grip[2]-(obj[2]+.008))<.013:
                phase=2
            memory['phase']=phase
            if phase==0:
                target=np.r_[behind,obj[2]+.06]
            elif phase==1:
                target=np.r_[behind,obj[2]+.008]
            else:
                target=np.r_[obj[:2]+.035*direction,obj[2]+.008]
            delta=target-grip
            gain=12 if phase==2 else 20
            return np.r_[np.clip(gain*delta,-1,1),0].astype(np.float32)
        elif policy=='guided':
            if 'dir' not in memory:
                memory['dir']=direction.copy()
            direction=memory['dir']
            behind=obj[:2]-.06*direction
            phase=memory.get('phase',0)
            if phase==0 and np.linalg.norm(grip[:2]-behind)<.03:
                phase=1
            memory['phase']=phase
            if phase==0:
                target=np.r_[behind,obj[2]+.045]
            else:
                target=np.r_[goal[:2]+.035*direction,obj[2]+.008]
        elif policy=='sweep':
            behind=obj[:2]-.045*direction
            pushing=memory.get('pushing',False)
            if np.linalg.norm(grip[:2]-behind)<.032:
                pushing=True
            memory['pushing']=pushing
            if pushing:
                target=np.r_[obj[:2]+.065*direction,obj[2]+.005]
            else:
                target=np.r_[behind,obj[2]+.025]
        elif policy=='direct':
            target=np.r_[obj[:2]+.035*direction,obj[2]+.015]
        else:
            behind=obj[:2]-.065*direction
            phase=memory.get('phase',0)
            if phase==0 and np.linalg.norm(grip[:2]-behind)<.018:
                phase=1
            if phase==1 and abs(grip[2]-(obj[2]+.008))<.012:
                phase=2
            memory['phase']=phase
            if phase==0:
                target=np.r_[behind,max(grip[2],obj[2]+.065)]
            elif phase==1:
                target=np.r_[behind,obj[2]+.008]
            else:
                target=np.r_[obj[:2]+.055*direction,obj[2]+.008]
        delta=target-grip
        gain=20
    return np.r_[np.clip(gain*delta,-1,1),0].astype(np.float32)
