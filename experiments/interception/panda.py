"""Headless Panda interception, sampled contact monitor and paired ablation."""

import copy
import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

MAX_SPEED = 0.45
MAX_ACCEL = 4.6
HEIGHT = 1.02
RADIUS = 0.017
DEPTH = 0.075
GRAVITY = 9.81
OFFSET = 0.16
HORIZON = 0.820


@dataclass(frozen=True)
class Layout:
    x: float
    y: float
    landings: np.ndarray
    velocities: np.ndarray
    fall: float
    aperture: float
    mass: float


def layouts(count):
    """Sample the independent layouts, then cross every layout with both sides."""
    rng = np.random.default_rng(786443691)
    ranges = np.array(
        [
            (-0.124, -0.101),
            (-0.377, -0.340),
            (0.106, 0.110),
            (0.018, 0.021),
            (0.042, 0.046),
            (0.505, 0.514),
            (0.039, 0.043),
            (0.022, 0.030),
        ]
    )
    for _ in range(count):
        x, y, d, e, b, fall, aperture, mass = np.round(rng.uniform(*ranges.T), 7)
        signs = rng.choice([-1, 1], 2)
        landings = np.array(
            [
                (side * d + member * e * signs[group], member * b)
                for group, side in enumerate([-1, 1])
                for member in [-1, 1]
            ]
        )
        velocities = np.round(rng.uniform(-0.036, 0.036, size=(4, 2)), 7)
        yield Layout(x, y, landings, velocities, fall, aperture, mass)


def separation(q, dt, cut):
    """Minimum excess separation in metres over all admissible entry times.

    At the scanner cut test only cross-group pairs. At identity test every pair.
    Two mouths that were identical through the cut have the same velocity.
    Their subsequent relative speed is limited by both acceleration and speed.
    """
    c = q.aperture - RADIUS
    extra = 2 * math.sin(math.radians(1.5)) * math.sqrt(2 * c * c + 0.008**2) + 1e-7
    t = np.arange(round(HORIZON / dt) + 1) * dt
    z = GRAVITY / 2 * (q.fall**2 - t * (t + dt))
    t = t[(-0.013 - extra <= z) & (z <= 0.005 + extra)]
    n = np.maximum(0, np.rint((np.minimum.outer(t, t) - cut) / dt))
    k = np.minimum(n, np.floor(MAX_SPEED / (dt * MAX_ACCEL)))
    spread = 2 * dt * (MAX_ACCEL * dt * k * (k + 1) / 2 + (n - k) * MAX_SPEED)
    spread += MAX_SPEED * abs(np.subtract.outer(t, t))
    at = q.landings[None, :, :] + (t - q.fall)[:, None, None] * q.velocities[None, :, :]
    margins = []
    for i in range(4):
        for j in range(i):
            if cut == 0.368 and i // 2 == j // 2:
                continue
            distance = abs(at[:, i, None, :] - at[None, :, j, :])
            minimum = np.maximum(0, distance - 2 * (c + extra))
            margins.append((np.linalg.norm(minimum, axis=-1) - spread).min())
    return min(margins)


@lru_cache(maxsize=1)
def panda_table():
    """Build the Panda and table with assets supplied by the installed robosuite."""
    level = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        import robosuite

        env = robosuite.make(
            "Door",
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
        )
        try:
            env.reset()
            root = ET.fromstring(env.model.get_xml())
        finally:
            env.close()
    finally:
        logging.disable(level)
    world = root.find("worldbody")
    world.remove(world.find("body[@name='Door_main']"))
    return ET.tostring(root, encoding="unicode")


def vector(values):
    return " ".join(map(str, values))


def scene(q, dt):
    root = ET.fromstring(panda_table())
    world = root.find("worldbody")
    root.find("option").attrib.update(
        timestep=str(dt), density="0", viscosity="0", gravity="0 0 -9.81"
    )
    grip = world.find(".//body[@name='gripper0_right_eef']")
    cup = ET.SubElement(grip, "body", name="receiver", pos=vector([0, OFFSET, 0]), quat="0 1 0 0")
    ET.SubElement(cup, "site", name="mouth", pos="0 0 0", size=".0001")
    a = q.aperture

    def box(name, pos, size, mass):
        ET.SubElement(
            cup,
            "geom",
            type="box",
            name=name,
            pos=vector(pos),
            size=vector(size),
            mass=str(mass),
            friction=".42 .001 .0001",
            solref=".005 1",
            solimp=".88 .96 .001",
        )

    box("basepad", [0, 0, -DEPTH - 0.004], [a + 0.006, a + 0.006, 0.004], 0.065)
    for sign in (-1, 1):
        box(f"guardX{sign}", [sign * (a + 0.003), 0, -DEPTH / 2], [0.003, a, DEPTH / 2], 0.023)
        box(
            f"guardY{sign}",
            [0, sign * (a + 0.003), -DEPTH / 2],
            [a + 0.006, 0.003, DEPTH / 2],
            0.023,
        )
    box(
        "bracket",
        [0, (OFFSET + a + 0.006) / 2, -0.008],
        [0.008, (OFFSET - a - 0.006) / 2, 0.006],
        0.05,
    )

    for i, (xy, v) in enumerate(zip(q.landings, q.velocities)):
        at = [
            q.x + xy[0] - v[0] * q.fall,
            q.y + xy[1] - v[1] * q.fall,
            HEIGHT + GRAVITY * q.fall**2 / 2,
        ]
        body = ET.SubElement(world, "body", name=f"b{i}", pos=vector(at))
        ET.SubElement(body, "freejoint", name=f"flight{i}")
        ET.SubElement(
            body,
            "geom",
            name=f"ball{i}",
            type="sphere",
            size=str(RADIUS),
            mass=str(q.mass),
            solref=".005 1",
            solimp=".88 .96 .001",
            friction=".42 .001 .0001",
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@dataclass
class Trace:
    # State at tick i precedes the command and contact interval labelled i.
    pose: np.ndarray
    rotation: np.ndarray
    balls: np.ndarray
    joints: np.ndarray
    rates: np.ndarray
    torque: np.ndarray
    events: np.ndarray
    loads: np.ndarray
    bracket: np.ndarray
    other: np.ndarray

    @classmethod
    def empty(cls, ticks):
        # Contact flags and forces use the order base, other cup, table, non-cup.
        return cls(
            np.empty((ticks, 3)),
            np.empty((ticks, 3, 3)),
            np.empty((ticks, 4, 3)),
            np.empty((ticks, 7)),
            np.empty((ticks, 7)),
            np.empty((ticks, 7)),
            np.zeros((ticks, 4, 4), bool),
            np.zeros((ticks, 4, 4)),
            np.zeros((ticks, 4), bool),
            np.zeros(ticks, bool),
        )

    def check_prefix(self, other, cut):
        for name, values in vars(self).items():
            stop = cut + int(name in ("pose", "rotation", "balls", "joints", "rates"))
            if not np.array_equal(values[:stop], getattr(other, name)[:stop]):
                raise ValueError(f"Different {name} histories at cut {cut}")


class Panda:
    """One layout and step size, starting each branch at the same initial state."""

    def __init__(self, q, dt):
        m = self.model = scene(q, dt)
        d = self.initial = mj.MjData(m)
        self.site = m.site("mouth").id
        self.body = m.body("receiver").id
        self.origin = np.array([q.x, q.y, HEIGHT])
        d.qpos[7:9] = [0.008, -0.008]
        d.ctrl[7:] = d.qpos[7:9]

        def residual(joints):
            d.qpos[:7] = joints
            mj.mj_forward(m, d)
            return np.r_[
                d.site_xpos[self.site] - self.origin,
                0.15 * (d.site_xmat[self.site] - np.eye(3).ravel()),
            ]

        fit = least_squares(
            residual,
            [0.2, 0.35, -0.5, -2.45, 0.46, 2.74, 1.66],
            bounds=m.jnt_range[:7].T,
            gtol=1e-12,
        )
        if np.linalg.norm(residual(fit.x)) >= 1e-6:
            raise ValueError("Could not initialize the mouth at the common pose")
        d.qvel[9::6] = q.velocities[:, 0]
        d.qvel[10::6] = q.velocities[:, 1]
        mj.mj_forward(m, d)
        self.balls = [m.geom(f"ball{i}").id for i in range(4)]
        self.base = m.geom("basepad").id
        self.table = m.geom("table_collision").id
        self.bracket = m.geom("bracket").id
        self.cup = set(np.flatnonzero(m.geom_bodyid == self.body))
        # Keep the compiled mass and inertia. Only the contact mask differs.
        self.filtered = copy.copy(m)
        self.filtered.geom_contype[self.bracket] = 0
        self.filtered.geom_conaffinity[self.bracket] = 0
        if not m.geom_contype[self.bracket]:
            raise ValueError("The intact bracket must have collisions enabled")

    def roll(self, commands, *, filtered=False):
        m = self.filtered if filtered else self.model
        d = copy.copy(self.initial)
        trace = Trace.empty(len(commands))
        jac = np.zeros((6, m.nv))
        deriv = np.zeros_like(jac)
        mass = np.zeros((m.nv, m.nv))
        force = np.zeros(6)
        for i, (pos, velocity, acc) in enumerate(commands):
            mj.mj_step1(m, d)
            point = d.site_xpos[self.site]
            R = d.site_xmat[self.site].reshape(3, 3)
            mj.mj_jacSite(m, d, jac[:3], jac[3:], self.site)
            mj.mj_jacDot(m, d, deriv[:3], deriv[3:], point, self.body)
            mj.mj_fullM(m, mass, d.qM)

            # Resolved acceleration with posture damping and wrist leveling.
            delta = self.origin - point
            delta[:2] += pos
            rotation = 0.5 * np.array([R[1, 2] - R[2, 1], R[2, 0] - R[0, 2], R[0, 1] - R[1, 0]])
            error = jac @ d.qvel
            error[:2] -= velocity
            target = np.empty(6)
            target[:3] = delta * 4900
            target[3:] = rotation * 3600
            target[:2] += acc
            J = jac[:, :7]
            damping = -7 * d.qvel[:7]
            rhs = target - 132 * error - deriv @ d.qvel - J @ damping
            solution = damping + J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 1e-6, rhs)
            torque = mass[:7, :7] @ solution + d.qfrc_bias[:7] - d.qfrc_passive[:7]
            d.ctrl[:7] = torque

            trace.pose[i] = point
            trace.rotation[i] = R
            trace.balls[i] = d.qpos[9:].reshape(4, 7)[:, :3]
            trace.joints[i] = d.qpos[:7]
            trace.rates[i] = d.qvel[:7]
            trace.torque[i] = torque
            if i == len(commands) - 1:
                break
            mj.mj_step2(m, d)
            for f in range(d.ncon):
                a, b = map(int, d.contact[f].geom)
                if a not in self.balls and b not in self.balls:
                    trace.other[i] = True
                    continue
                ball, other = (a, b) if a in self.balls else (b, a)
                k = self.balls.index(ball)
                kind = (
                    0
                    if other == self.base
                    else 1
                    if other in self.cup
                    else 2
                    if other == self.table
                    else 3
                )
                mj.mj_contactForce(m, d, f, force)
                trace.events[i, k, kind] = True
                trace.loads[i, k, kind] += force[0]
                if other == self.bracket:
                    trace.bracket[i, k] = True
        if not all(np.isfinite(a).all() for a in vars(trace).values()):
            raise ValueError("Nonfinite simulation state")
        return trace


def grade(q, model, trace, z):
    """Return the failed contract checks for target z. Empty means completion."""
    dt = model.opt.timestep
    rel = np.einsum("nij,ni->nj", trace.rotation, trace.balls[:, z] - trace.pose)
    crossings = np.flatnonzero(rel[:, 2] <= 0)
    t = crossings[0] if len(crossings) else len(rel) - 1
    tail = rel[-round(0.1 / dt) - 1 :]
    p = trace.pose[: t + 1]
    v = np.diff(p, axis=0) / dt
    dv = np.diff(v, axis=0, prepend=np.zeros((1, 3)))
    c = q.aperture - RADIUS
    e = trace.events
    checks = dict(
        entry=(-0.008 <= rel[t, 2] <= 0 and abs(rel[t, :2]).max() <= c),
        free=not e[:t, z, :2].any(),
        clear=not (
            e[:, z, 2].any()
            or trace.other.any()
            or e[:, :, 3].any()
            or e[:, np.arange(4) != z, :2].any()
        ),
        seated=(
            abs(tail[:, :2]).max() <= c + 0.0008
            and abs(tail[:, 2] + DEPTH - RADIUS).max() <= 0.002
            and trace.loads[-len(tail) : -1, z, 0].min() > 0.015
        ),
        load=trace.loads[:, z, :2].sum(1).max() <= 100,
        level=(
            abs(p[:, 2] - HEIGHT).max() <= 0.005
            and np.trace(trace.rotation[: t + 1], axis1=1, axis2=2).min()
            >= 1 + 2 * math.cos(3 * math.pi / 180)
        ),
        velocity=np.linalg.norm(v, axis=1).max() <= MAX_SPEED,
        acceleration=np.linalg.norm(dv, axis=1).max() / dt <= MAX_ACCEL,
        joint=(
            (trace.joints >= model.jnt_range[:7, 0]) & (trace.joints <= model.jnt_range[:7, 1])
        ).all(),
        vel=(abs(trace.rates) <= [2.17] * 4 + [2.61] * 3).all(),
    )
    return [name for name, passed in checks.items() if not passed]
