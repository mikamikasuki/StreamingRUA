"""Rate-limited actuator with hidden lag, backlash, saturation and axis coupling.
Public geometry is expressed in normalized position coordinates.
"""
import numpy as np

def layout(seed, dim=3, horizon=36, n=8):
    r = np.random.default_rng(seed)
    # Sites occupy a reachable workspace around the origin.
    direction = r.normal(size=(n, dim))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    z = direction * r.uniform(.42, .82, (n, 1))
    p = r.uniform(.6, 1.4, n)
    p /= p.sum()
    # Nested instruction partitions, independent of rollout actions.
    perm = r.permutation(n)
    rank = np.argsort(perm)
    ticks = [0, horizon//5, 2*horizon//5, 3*horizon//5, 4*horizon//5]
    a = np.empty((n, horizon), dtype=np.int64)
    for t in range(horizon):
        stage = sum(t >= k for k in ticks)-1
        a[:, t] = rank // max(1, int(np.ceil(n / (2**stage))))
    # Independent public actuator calibration parameters.
    gain = r.uniform(.045, .075, (horizon, dim))
    gain *= (1 + .09*np.sin(np.arange(horizon)[:,None]*.37
                             + r.uniform(0, 6.28, (1, dim))))
    retention = r.uniform(.32, .58, dim)
    backlash = r.uniform(.08, .19, dim)
    # Fixed weak cross-axis coupling, diagonally dominant.
    coupling = np.eye(dim) + r.uniform(-.12, .12, (dim, dim)) * (1-np.eye(dim))
    return dict(z=z, p=p, a=a, gain=gain, retention=retention,
                backlash=backlash, coupling=coupling)

def nominal_gain(spec):
    """Open-loop independent-axis displacement per unit command before lag/coupling."""
    return spec['gain'].copy()

class Simulator:
    def __init__(self, spec, target_index):
        self.spec = spec
        self.target_index = int(target_index)
        self.t = 0
        self.position = np.zeros(spec['z'].shape[1])
        self.velocity = np.zeros_like(self.position)
        self.direction = np.zeros_like(self.position)
        self.slack = np.zeros_like(self.position)

    def observation(self):
        label = None if self.t >= self.spec['a'].shape[1] else int(self.spec['a'][self.target_index, self.t])
        return self.position.copy(), label

    def step(self, u):
        s = self.spec
        if self.t >= len(s['gain']):
            raise ValueError('horizon exhausted')
        u = np.asarray(u, dtype=float)
        if u.shape != self.position.shape or not np.isfinite(u).all() or np.any(np.abs(u)>1):
            raise ValueError('command must be finite, dimension matched and in [-1,1]')
        # Reversals consume a finite amount of command travel before motion.
        sign = np.sign(u)
        reversal = (sign != 0) & (self.direction != 0) & (sign != self.direction)
        self.slack[reversal] = s['backlash'][reversal]
        active = sign != 0
        self.direction[active] = sign[active]
        amount = np.abs(u)
        effective = sign * np.maximum(0, amount-self.slack)
        self.slack = np.maximum(0, self.slack-amount)
        # Smooth saturation and lag, followed by cross-axis mechanical coupling.
        drive = np.tanh(1.35*effective) / np.tanh(1.35)
        self.velocity = s['retention']*self.velocity + (1-s['retention'])*drive
        self.position += s['gain'][self.t] * (s['coupling'] @ self.velocity)
        self.t += 1
        return self.position.copy()
