"""Fetch arm with four public sites and three controllers. One control tick is 0.25 simulated seconds."""
import copy
import io
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, np, probe
from streamingrua import construct

CONTROLLERS = dict(pursuit="reactive", rolling_mpc="mpc", streamingrua="choice")
LABELS = "ABCD"
DT = .25
T = 32
TOL = .05
ACTION_SCALE = .4

class Plant:
    def __init__(self, seed, method, reveal_tick=21):
        import gymnasium as gym
        import gymnasium_robotics as robotics
        gym.register_envs(robotics)
        method = CONTROLLERS.get(method, method)
        if method not in ('reactive','mpc','choice'):
            raise ValueError(method)
        if not 0 <= reveal_tick < T:
            raise ValueError(reveal_tick)
        self.method, self.reveal_tick = method, reveal_tick
        self.env = gym.make('FetchReach-v4', render_mode='rgb_array', max_episode_steps=1000)
        obs, _ = self.env.reset(seed=int(seed))
        self.state = obs['observation'].copy()
        # Hide the native single-goal marker; the public site map is drawn in jpeg().
        self.env.unwrapped.goal = np.array([0., 0., -10.])
        origin = self.state[:3].copy()
        # Four publicly visible sites, fixed throughout the episode.
        offsets = np.array([[.17,0,0], [.05,-.21,-.04],
                                        [-.17,.13,-.025], [.16,.19,-.035]])
        rng = np.random.default_rng(int(seed))
        angle = rng.uniform(-.10,.10)
        c,s = np.cos(angle),np.sin(angle)
        offsets[:,:2] = offsets[:,:2] @ np.array([[c,s],[-s,c]])
        offsets += rng.uniform(-.008,.008,offsets.shape)
        self.goals = origin + offsets
        self.tick = 0
        self.command = None
        self.commands = []
        self.promises = []
        self.last_action = np.zeros(4)
        self.last_runtime = 0.
        with probe('fetch') as f:
            K = f['K'].copy() * .032 * ACTION_SCALE
            drift = f['drift'].copy() * .032
        # Sample the calibrated impulse response at coarse tick boundaries.
        boundaries = [round(6.25 * j) for j in range(1,T+1)]
        self.K = np.array([K[min(n-1,len(K)-1)] for n in boundaries])
        self.bias = np.vstack([np.zeros(3), [drift[min(n-1,len(drift)-1)] for n in boundaries]])
        self.gain = np.diagonal(self.K[::-1],axis1=1,axis2=2).copy()

    def project(self):
        t = self.tick
        y = self.state[:3].copy() + self.bias[-1] - self.bias[t]
        for i,u in enumerate(self.commands):
            # Difference between displacement at terminal and at current time.
            y += (self.K[T-i-1] - self.K[t-i-1]) @ u[:3]
        return y

    def reachability(self):
        if self.tick == T:
            margin = TOL - np.abs(self.goals-self.state[:3])
        else:
            y = self.project()
            margin = self.gain[self.tick:].sum(0) + TOL - np.abs(self.goals-y)
        return {k:dict(margin=float(m.min()), predicted=bool((m>=0).all()))
                for k,m in zip(LABELS,margin)}

    def _plan(self):
        t = self.tick
        y = self.project()
        # Only current command and a public prior are used. Future messages are unknown.
        ids = list(range(4)) if t < self.reveal_tick else [LABELS.index(self.command or "A")]
        weights = np.full(4,.2)
        weights[LABELS.index(self.command or "A")] = .4
        weights = weights[ids]
        weights /= weights.sum()
        labels = np.zeros((len(ids),T-t),dtype=int)
        for j in range(T-t):
            if t+j >= self.reveal_tick:
                labels[:,j] = np.arange(len(ids))
        targets = self.goals[ids]
        if len(ids)==1:
            self.promises = [LABELS[ids[0]]] if np.all(np.abs(targets[0]-y) <= self.gain[t:].sum(0)+.025) else []
            return np.clip((targets[0]-y)/self.gain[t],-1,1)
        gain = self.gain[t:]
        sol = construct(y, targets, weights, labels, gain, np.full_like(targets,.025))
        self.promises = [LABELS[ids[i]] for i in np.flatnonzero(sol.keep)]
        if not sol.keep.any():
            return np.clip((targets[weights.argmax()]-y)/self.gain[t],-1,1)
        if self.method == 'mpc':
            # Enumerate all nonempty candidate subsets. Maximize predicted hit
            # probability, then minimize expected squared terminal error.
            best = None
            for mask in range(1,1<<len(ids)):
                subset = [i for i in range(len(ids)) if mask>>i&1]
                candidate = construct(y, targets[subset], weights[subset]/weights[subset].sum(),
                                      labels[subset], gain, np.full_like(targets[subset],.025))
                j = max(0, min(self.reveal_tick-t-1, len(gain)-1))
                path = candidate.path[0,0]
                # Evaluate first action with a full remaining-budget continuation
                # under each possible revealed goal.
                remaining = gain[j+1:].sum(0)
                post = candidate.path[0,j]
                ends = np.clip(targets,post-remaining,post+remaining)
                hits = (np.abs(ends-targets)<=.025+1e-9).all(1)
                score = (float(weights@hits), -float(weights@((ends-targets)**2).sum(1)))
                if best is None or score > best[0]:
                    best = (score,path)
                    best_hits = hits.copy()
            post = best[1]
            self.promises = [LABELS[ids[i]] for i in np.flatnonzero(best_hits)]
        else:
            post = sol.path[0,0]
        return np.clip((post-y)/gain[0],-1,1)

    def _action(self):
        if self.method == 'reactive':
            target = self.goals[LABELS.index(self.command or 'A')]
            self.promises = []
            return np.clip((target-self.project())/self.gain[self.tick],-1,1)
        return self._plan()

    def raw_step(self, u, on_native_step=None):
        """Advance one public tick with a pulse and zero-input native holds."""
        if self.tick >= T: raise RuntimeError('episode finished')
        u = np.asarray(u,dtype=float).reshape(-1)
        if len(u)==3: u=np.r_[u,0.]
        if len(u)!=4 or not np.isfinite(u).all() or np.any(abs(u)>1+1e-7):
            raise ValueError('invalid action')
        u = np.clip(u,-1,1).astype(np.float32)
        n = round(6.25*(self.tick+1))-round(6.25*self.tick)
        for j in range(n):
            if on_native_step is not None: on_native_step(j,n)
            obs,_,_,trunc,_ = self.env.step(u*ACTION_SCALE if j==0 else np.zeros(4,dtype=np.float32))
            if trunc: raise RuntimeError('unexpected native truncation')
        self.state = obs['observation'].copy()
        self.commands.append(u.astype(float))
        self.last_action = u.astype(float)
        self.tick += 1
        return self.state.copy()

    def step(self, command=None, on_native_step=None):
        """A non-None command replaces the persistent goal. None leaves it unchanged."""
        if command is not None:
            if command not in LABELS or len(command)!=1: raise ValueError('expected A-D')
            self.command = command
        tic = time.perf_counter()
        u = self._action()
        self.last_runtime = time.perf_counter()-tic
        self.raw_step(u, on_native_step)
        return self.observe()

    def observe(self):
        return dict(tick=self.tick,time=self.tick*DT,position=self.state[:3].tolist(),
                    velocity=self.state[3:6].tolist(),
                    goals={k:v.tolist() for k,v in zip(LABELS,self.goals)},
                    command=self.command,target=self.command or "A",action=self.last_action.tolist(),
                    promises=list(self.promises),reachability=self.reachability(),
                    runtime=self.last_runtime,done=self.tick>=T)

    def hits(self):
        return {k:bool(np.linalg.norm(self.state[:3]-g)<=TOL) for k,g in zip(LABELS,self.goals)}

    def snapshot(self):
        import mujoco
        m,d=self.env.unwrapped.model,self.env.unwrapped.data
        spec=mujoco.mjtState.mjSTATE_INTEGRATION
        buf=np.empty(mujoco.mj_stateSize(m,spec))
        mujoco.mj_getState(m,d,buf,spec)
        return dict(physics=buf,tick=self.tick,command=self.command,state=self.state.copy(),
                    commands=copy.deepcopy(self.commands),promises=list(self.promises),
                    action=self.last_action.copy(),runtime=self.last_runtime,
                    elapsed=self.env._elapsed_steps)

    def restore(self,s):
        import mujoco
        m,d=self.env.unwrapped.model,self.env.unwrapped.data
        mujoco.mj_setState(m,d,s['physics'],mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(m,d)
        self.tick,self.command=s['tick'],s['command']
        self.state=s['state'].copy()
        self.commands=copy.deepcopy(s['commands'])
        self.promises=list(s['promises'])
        self.last_action=s['action'].copy()
        self.last_runtime=s['runtime']
        self.env._elapsed_steps=s['elapsed']

    def jpeg(self):
        from PIL import Image, ImageDraw
        im=Image.fromarray(self.env.render()).convert('RGB')
        # A labelled top-down inset uses the actual measured position and sites.
        d=ImageDraw.Draw(im)
        w,h=im.size
        x0,y0,x1,y1=w-168,8,w-8,168
        d.rectangle((x0,y0,x1,y1),fill=(23,30,39),outline=(190,200,210))
        center=self.goals.mean(0)
        def xy(p):
            return (int((x0+x1)/2+(p[1]-center[1])*300),
                    int((y0+y1)/2-(p[0]-center[0])*300))
        for k,g in zip(LABELS,self.goals):
            x,y=xy(g);d.ellipse((x-4,y-4,x+4,y+4),fill=(255,185,70))
            d.text((x+5,y-7),k,fill='white')
        x,y=xy(self.state[:3]);d.ellipse((x-4,y-4,x+4,y+4),fill=(70,220,255))
        d.text((8,8),f'Time {self.tick*DT:.2f}s',fill='white')
        b=io.BytesIO();im.save(b,format='JPEG',quality=85);return b.getvalue()

    def close(self):
        self.env.close()
