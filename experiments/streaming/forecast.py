"""Forecast when preserving choices pays, then run the actuator. Section 6, Figure 4A-B.

python forecast.py predict    forecast from nominal gains alone
python forecast.py evaluate   execute four controllers at every delay
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from common import OUT, WORKERS, layouts, np
from streamingrua import ComponentStream
from actuator import Simulator, layout
DELAYS=tuple(range(30))
METHODS=('mean','stream0','stream17','mpc')
OUT=OUT/'forecast'
SEEDS=layouts(720000,1024)
STARTS=range(SEEDS.start,SEEDS.stop,16)
def shifted(s,d):
    a=s['a']
    if not d:return a.copy()
    return np.concatenate([np.repeat(a[:,:1],d,axis=1),a[:,:-d]],axis=1)
def predict_chunk(start):
    rows=[]
    for seed in range(start,min(start+16,SEEDS.stop)):
        s=layout(seed); z,p,g=s['z'],s['p'],s['gain']
        h=int(np.random.default_rng(991000000+seed).choice(len(p),p=p))
        vals=[]
        for d in DELAYS:
            a=shifted(s,d);x=np.zeros(z.shape[1])
            for t in range(len(g)):
                group=a[:,t]==a[h,t]
                aim=p[group]@z[group]/p[group].sum()
                x=x+g[t]*np.clip((aim-x)/g[t],-1,1)
            masses=[]
            for noise in (0.,.17):
                ctl=ComponentStream(z,p,a,g,.08,noise=noise*g)
                dec=ctl.plan(0,int(a[0,0]),np.zeros(z.shape[1]))
                masses.append(float(p[list(dec.keep)].sum()))
            vals.append([float(np.max(abs(x-z[h]))<=.08),*masses])
        rows.append(vals)
    return rows
def predict():
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        rows=[r for chunk in pool.map(predict_chunk,STARTS) for r in chunk]
    arr=np.array(rows).mean(0)
    curves={str(d):dict(mean=float(v[0]),nominal_mass=float(v[1]),robust_mass=float(v[2]),predicted_gain=float(v[1]-v[0])) for d,v in zip(DELAYS,arr)}
    window=[d for d,v in zip(DELAYS,arr) if v[1]-v[0]>.05]
    result=dict(curves=curves,window_gt_5pp=window,
       argmax=int(DELAYS[int(np.argmax(arr[:,1]-arr[:,0]))]),
       first_mean_below_half=next((d for d,v in zip(DELAYS,arr) if v[0]<.5),None),
       first_choice_below_half=next((d for d,v in zip(DELAYS,arr) if v[1]<.5),None),
       first_robust_below_half=next((d for d,v in zip(DELAYS,arr) if v[2]<.5),None),
       delays=DELAYS)
    (OUT/'prediction.json').write_text(json.dumps(result,indent=2))
    print('Gain above five points at delays',window,'peak at',result['argmax'])
def rollout(s,a,h,m):
    z,p,g=s['z'],s['p'],s['gain']
    sim=Simulator(dict(s,a=a),h)
    x,hist=sim.observation()
    t0=time.perf_counter();pred=None;mass=None
    if m!='mean':
        ctl=ComponentStream(z,p,a,g,.08,noise=.17*g if m=='stream17' else 0.)
    for t in range(len(g)):
        group=a[:,t]==hist
        if m=='mean':
            aim=p[group]@z[group]/p[group].sum()
            u=np.clip((aim-x)/g[t],-1,1)
        else:
            dec=ctl.plan(t,hist,x)
            if t==0:
                pred=h in dec.keep;mass=float(p[list(dec.keep)].sum())
            u=dec.command
            if m=='mpc' and dec.keep:
                ids=list(dec.keep)
                if len(ids)==1:
                    u=np.clip((z[ids[0]]-x)/g[t],-1,1)
                else:
                    # A is current one-step reachable box. W is the box
                    # allowing the chosen requests to reach their terminal
                    # boxes after this command under the nominal integrator.
                    lo=np.maximum(x-g[t],(z[ids]-.08).max(0)-ctl.q[t])
                    hi=np.minimum(x+g[t],(z[ids]+.08).min(0)+ctl.q[t])
                    aim=(lo+hi)/2
                    u=np.clip((aim-x)/g[t],-1,1)
        x=sim.step(u)
        x,hist=sim.observation()
    sec=time.perf_counter()-t0
    err=float(np.max(abs(x-z[h])))
    hit=bool(err<=.08)
    return [int(hit),err,sec, None if pred is None else int(pred),mass]
def evaluate_chunk(start):
    path=OUT/'chunks'/f'{start}.json'
    # Changing LAYOUTS can shorten or extend the last cached chunk.
    count=min(16,SEEDS.stop-start)
    rows=json.loads(path.read_text()) if path.exists() else []
    if len(rows)>=count:return rows[:count]
    for seed in range(start+len(rows),start+count):
        s=layout(seed)
        h=int(np.random.default_rng(991000000+seed).choice(len(s['p']),p=s['p']))
        rows.append([[rollout(s,shifted(s,d),h,m) for m in METHODS] for d in DELAYS])
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,separators=(',',':')))
    tmp.replace(path)
    return rows
def evaluate():
    (OUT/'chunks').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        rows=[r for chunk in pool.map(evaluate_chunk,STARTS) for r in chunk]
    hit=np.array(rows,dtype=object)[:,:,:,0].astype(float).mean(0)
    print('delay  mean pursuit  StreamingRUA  +reserve  rolling MPC')
    for d,v in zip(DELAYS,hit):print(f'{d:5}'+''.join(f'{100*x:13.1f}' for x in v))
if __name__=='__main__':
    {'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
