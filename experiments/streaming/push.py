"""Choices under contact, learned on FetchPush. Section 6 and Appendix L.

python push.py calibrate   run the 1,024 calibration layouts
python push.py forecast    fit the menu, then choose a motion on 512 new layouts
python push.py execute     run and score the chosen motions
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from common import OUT, WORKERS, layouts, np
from streamingrua.fetch import PREFIXES, TASK, command, episode, features, reset_pair
from streamingrua.menu import ContinuationMenu
save=OUT/'push';dest=save/'calibration'
env=None
def block(args):
    global env
    split,first,n=args
    path=dest/f"{split}_{first}.npz"
    if path.exists():return
    if env is None:
        import gymnasium as gym,gymnasium_robotics as gr
        gym.register_envs(gr)
        env=gym.make(TASK)
        assert env.spec.max_episode_steps==50
    results=[];features_list=[]
    for seed in range(first,first+n):
        delay=int(np.random.default_rng(seed+2000000).choice([12,24,32,38,42]))
        state,goals=reset_pair(env,seed)
        features_list.append(features(state,goals,delay))
        row=np.array([[episode(env,seed,p,delay,m)[:3] for m in (0,1)] for p in PREFIXES])
        assert np.max(abs(row[:,0,2]-row[:,1,2]))<1e-9
        results.append(row)
    tmp=path.with_suffix(".part.npz")
    np.savez(tmp,features=features_list,results=results,seeds=np.arange(first,first+n))
    tmp.replace(path)
def load():
    x,y=zip(*[(z['features'],z['results'][:,:,:,0]) for z in map(np.load,sorted(dest.glob('train_*.npz')))])
    return np.concatenate(x),np.concatenate(y)
P=np.array([.7,.3])
seeds=np.arange(60000,60512)
def forecast():
 import gymnasium as gym,gymnasium_robotics as gr
 gym.register_envs(gr)
 e=gym.make(TASK)
 x,y=load()
 model=ContinuationMenu().fit(x,y)
 for tick in (38,42):
  X=np.stack([features(*reset_pair(e,int(k)),tick) for k in seeds])
  pred=model.predict(X)
  chosen=model.choose(pred,P)
  timer=int((y[x[:,0]==tick]@P).mean(0).argmax())
  flags=(pred[:,timer]<.5)&(pred[np.arange(len(X)),chosen]>=.5)
  np.savez(save/f'pred{tick}.npz',seeds=seeds,chosen=chosen,timer=timer,pred=pred,flags=flags,X=X)
  print(tick,PREFIXES[timer],flags.sum())
 e.close()
localenv=None
def execute(job):
 global localenv
 import gymnasium as gym,gymnasium_robotics as gr
 if localenv is None:
  gym.register_envs(gr);localenv=gym.make(TASK)
 e=localenv
 tick,start=job;path=save/f'data{tick}_{start}.npz'
 if path.exists():return
 out=[]
 with np.load(save/f'pred{tick}.npz') as data:
  for j in range(start,start+8):
   seed=int(seeds[j])
   assert np.array_equal(features(*reset_pair(e,seed),tick),data["X"][j])
   codes=[int(data['timer']),int(data['chosen'][j])]
   vals=np.zeros((2,6,2))
   for delay in (0,1):
    for a in (range(6) if delay==0 else set(codes)):
     for m in (0,1):
      state,goals=reset_pair(e,seed);memory={}
      for t in range(50):
       u=np.zeros(4,np.float32) if t<delay else command(state,goals,PREFIXES[a],t-delay,m if t>=tick else None,memory)
       obs,_,_,_,_=e.step(u);state=obs['observation']
      vals[delay,a,m]=np.linalg.norm(obs['achieved_goal']-goals[m])<.05
   for a in set(range(6))-set(codes):vals[1,a]=np.nan
   out.append(vals)
 tmp=path.with_suffix('.part.npz');np.savez(tmp,outcomes=out);tmp.replace(path)
def analyze():
 for tick in (38,42):
  z=np.concatenate([np.load(save/f'data{tick}_{i}.npz')['outcomes'] for i in range(0,512,8)])
  with np.load(save/f'pred{tick}.npz') as data:
   chosen=z[np.arange(512),1,data['chosen']]@P;timed=z[:,1,int(data['timer'])]@P
   print(f'tick {tick}  by geometry {100*chosen.mean():.2f}%  by time alone {100*timed.mean():.2f}%')
if __name__=='__main__':
 dest.mkdir(parents=True,exist_ok=True)
 if sys.argv[1]=='calibrate':
  with ProcessPoolExecutor(WORKERS) as pool:list(pool.map(block,[('train',i,8) for i in range(20000,20000+len(layouts(0,1024)),8)]))
 elif sys.argv[1]=='forecast':forecast()
 else:
  with ProcessPoolExecutor(WORKERS) as pool:list(pool.map(execute,[(t,i) for t in (38,42) for i in range(0,512,8)]))
  analyze()
