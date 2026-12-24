"""Paths, worker count and simulated arms shared by the experiments."""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MUJOCO_GL", "egl" if os.name == "posix" else "glfw")
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data/streaming"
OUT = Path(os.getenv("STREAMINGRUA_OUT", ROOT / "results/streaming"))
WORKERS = int(os.getenv("WORKERS", os.cpu_count() or 1))
SUITE = dict(panda="Panda", ur5e="UR5e", iiwa="IIWA", kinova3="Kinova3", jaco="Jaco")
ARMS = ("fetch", "meta", *SUITE)


def layouts(first, count):
    """Seeds of the paper, or the first LAYOUTS of them for a quick run."""
    return range(first, first + min(count, int(os.getenv("LAYOUTS", count))))


class Arm:
    """End-effector displacement in command steps. Actions are normalized XYZ."""

    def __init__(self, name):
        self.name, self.scale = name, .032 if name == "fetch" else .01
        if name == "fetch":
            import gymnasium as gym
            import gymnasium_robotics as robotics
            gym.register_envs(robotics)
            self.env = gym.make("FetchReach-v4")
        elif name == "meta":
            import metaworld
            self.bench = metaworld.MT1("reach-v3", seed=123)
            self.env = self.bench.train_classes["reach-v3"]()
        else:
            import robosuite as suite
            from robosuite.controllers import load_composite_controller_config
            c = load_composite_controller_config(robot=SUITE[name])
            c["body_parts"]["right"].update(type="OSC_POSITION", output_max=.05, output_min=-.05)
            self.env = suite.make("Lift", robots=SUITE[name], controller_configs=c, has_renderer=False,
                                  has_offscreen_renderer=False, use_camera_obs=False, control_freq=20, horizon=10000)
            self.env.hard_reset = False
            self.pad = -np.ones(self.env.action_dim - 3)

    def reset(self, seed):
        if self.name == "fetch":
            x = self.env.reset(seed=seed)[0]["achieved_goal"]
        elif self.name == "meta":
            tasks = self.bench.train_tasks
            self.env.set_task(tasks[int(seed) % len(tasks)])
            x = self.env.reset(seed=seed)[0][:3]
        else:
            np.random.seed(seed)
            x = self.env.reset()["robot0_eef_pos"]
        self.x0 = np.array(x, float)
        return self.x0

    def step(self, u):
        if self.name == "fetch":
            x = self.env.step(np.r_[u, 0].astype("f"))[0]["achieved_goal"]
        elif self.name == "meta":
            x = self.env.step(np.r_[u, 0].astype("f"))[0][:3]
        else:
            x = self.env.step(np.r_[u, self.pad])[0]["robot0_eef_pos"]
        return (np.array(x, float) - self.x0) / self.scale


_arm = None


def arm(name):
    global _arm
    if _arm is None or _arm.name != name:
        _arm = Arm(name)
    return _arm


def probe(name):
    return np.load(DATA / f"probe_{name}.npz")
