"""A camera, a running clock and a late instruction. Section 6, Appendix G.

GPU_PYTHON=/path/to/python LAYOUTS=8 python live.py qwen05
The interpreter in GPU_PYTHON needs torch, transformers and the cached model.
"""
import json
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import OUT,np,probe
import gymnasium as gym,gymnasium_robotics as gr
from PIL import Image
from streamingrua import Pulse,Stream
from streamingrua.mailbox import Mailbox
from perception import RGBDAdapter
import rolling_mpc
gym.register_envs(gr)
@lru_cache(None)
def model():
    p=probe('fetch')
    return Pulse(p['K'],p['drift'],8)
clock=time.perf_counter
letters='ABCD'
class Worker:
    def __init__(self,mid,rev):
        self.proc=subprocess.Popen([os.environ['GPU_PYTHON'],str(HERE/'worker.py'),'--model',mid,'--revision',rev],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8')
        self.meta=json.loads(self.proc.stdout.readline())
        self.meta['warmup']=self('Select marker A.')
    def __call__(self,text):
        self.proc.stdin.write(json.dumps(dict(instruction=text,id=1))+'\n')
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())
    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=30)

def play(e,cam,worker,seed,mode,path):
    rng=np.random.default_rng(seed)
    goal=letters[seed%4]
    x0=e.reset(seed=seed)[0]['achieved_goal'].copy()
    m=model();dt=e.unwrapped.dt
    # Scene only. The controller receives images, camera calibration and hand position.
    fixture=np.array([[-1,-1,0],[-1,1,0],[1,-1,0],[1,1,0]])*rng.uniform(.068,.094)+rng.uniform(-.014,.014,3)+[-.075,0,.06]
    shift=rng.uniform(-.012,.012,3)
    xyz=x0+fixture
    text='Please move the gripper to marker '+goal+'.'
    frames=[];steps=[];cmd=[];events=[];x=np.zeros(3);tracks={}
    box=Mailbox(worker);received=None;planner=None
    labels=np.zeros((4,8),int);labels[:,5:]=np.arange(4)[:,None]
    p=np.array([.4,.2,.2,.2])
    begin=clock()
    def stamp():return round((clock()-begin)*1000,4)
    def poll():
        nonlocal received
        for v,status,b,c,ans in box.poll():
            events.append(dict(version=v,state=status,started=(b-begin)*1000,ready=(c-begin)*1000,seen=stamp(),answer=ans))
            if status=='accepted':received=ans['marker']
    for t in range(8):
        deadline=begin+(t+1)*dt
        if t==4:
            xyz=xyz+shift
            events.append(dict(request=stamp(),text=text,version=box.request(text,begin+8*dt)))
        data=dict(t=t,observation=stamp())
        view=cam.observe(e.unwrapped.data,dict(zip(letters,xyz)))
        frames.append(view[0].copy())
        est=cam.estimate(*view)
        tracks.update(est)
        data.update(perception_ready=stamp(),detected=list(est))
        poll()
        current=received
        now=clock()
        keep=[];value=None;slack=None
        if current in tracks:
            u=m.correct(x,cmd,(tracks[current]-x0)/.032)
        elif mode=='mpc' and len(tracks)==4:
            z=np.array([(tracks[k]-x0)/.032 for k in letters])
            if t<5:u,value,_=rolling_mpc.choose(m.project(x,cmd),z,p,labels[:,t:],m.gain[t:],.50)
            else:u=m.correct(x,cmd,p@z)
        elif mode=='choice' and len(tracks)==4:
            z=np.array([(tracks[k]-x0)/.032 for k in letters])
            if planner is None:planner=Stream(z,p,labels,m.gain,.50)
            else:
                for i,v in enumerate(z):planner.move(i,v)
            if t<5:
                q=planner.plan(t,0,m.project(x,cmd))
                u=q.command;keep=[letters[j] for j in q.keep];value=float(q.value)
                slack=q.clearance if np.isfinite(q.clearance) else None
            else:u=m.correct(x,cmd,p@z)
        elif mode=='mean' and len(tracks)==4:
            u=m.correct(x,cmd,(p@np.array([tracks[k] for k in letters])-x0)/.032)
        elif mode in ('wait','choice','mean','mpc') or 'A' not in tracks:u=np.zeros(3)
        else:u=m.correct(x,cmd,(tracks['A']-x0)/.032)
        data.update(plan_ms=(clock()-now)*1000,permission=stamp(),received=current,keep=keep,value=value,slack=slack,
                    estimates={k:v.tolist() for k,v in tracks.items()})
        # A missed action consumes its physical interval. No model waits.
        if clock()>deadline:u=np.zeros(3);data['miss']=True
        time.sleep(max(0,deadline-clock()))
        data.update(dispatch=stamp(),action=u.tolist())
        prev=x.copy()
        x=(e.step(np.r_[u,0].astype('f'))[0]['achieved_goal'].copy()-x0)/.032
        cmd.append(u)
        data.update(physical_sample=stamp(),hand=(x*.032+x0).tolist(),delta_mm=float(np.linalg.norm(x-prev)*32))
        steps.append(data)
    elapsed=stamp()
    box.close();poll()
    final=(x*.032+x0)
    error=float(abs(final-xyz[letters.index(goal)]).max())
    if seed<65008:
        for j,rgb in enumerate(frames):Image.fromarray(rgb).save(path.with_name(path.stem+f'_{j}.png'))
    return dict(name=mode,seed=seed,goal=goal,provisional='A',events=events,steps=steps,origin=x0.tolist(),
                sim_ms=dt*8000,wall_ms=elapsed,success=error<=.55*.032,error_m=error,
                evaluator_targets=xyz.tolist(),initial_targets=(xyz-shift).tolist(),model=worker.meta)


if __name__=='__main__':
    models={'qwen05':('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775'),
            'olmo1':('allenai/OLMo-2-0425-1B-Instruct','48d788eca847d4d7548f375ad03d3c9312f6139e'),
            'smollm17':('HuggingFaceTB/SmolLM2-1.7B-Instruct','31b70e2e869a7173562077fd711b654946d38674')}
    for key in sys.argv[1:] or ['qwen05']:
        out=OUT/'camera'/key;out.mkdir(exist_ok=True,parents=True)
        w=Worker(*models[key]);e=gym.make('FetchReach-v4');e.reset(seed=1);cam=RGBDAdapter(e.unwrapped.model)
        try:
            for seed in range(65000,65000+int(os.getenv('LAYOUTS','1'))):
                methods=['pursue','choice']+(['mpc','mean','wait'] if seed<65128 and key=='qwen05' else [])
                for mode in np.random.default_rng(seed).permutation(methods):
                    path=out/f'{seed}_{mode}.json'
                    if not path.exists():path.write_text(json.dumps(play(e,cam,w,seed,str(mode),path)))
                    r=json.loads(path.read_text());print(seed,mode,'goal',r['goal'],'success',r['success'],flush=True)
        finally:
            cam.close();w.close();e.close()
