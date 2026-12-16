"""Panda and compliant guide. Distances in MJCF are metres, servo targets are mm."""

import copy
import os

os.environ.setdefault("MUJOCO_GL", "disable")
import xml.etree.ElementTree as E
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def vec(x):
    return " ".join(map(str, x))


R = np.diag([1.0, -1.0, -1.0])


@lru_cache(maxsize=1)
def panda_scene():
    # Regenerate the original environment's geometry and resolve its installed assets.
    import robosuite as suite

    env = suite.make(
        "Door",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    try:
        env.reset()
        return env.model.get_xml()
    finally:
        env.close()


def build(i, s, dt):
    # Strip the door object before adding the insertion fixture.
    root = E.fromstring(panda_scene())
    world = root.find("worldbody")
    world.remove(world.find("body[@name='Door_main']"))
    root.find("option").set("timestep", str(dt))
    grip = world.find(".//body[@name='gripper0_right_eef']")
    E.SubElement(
        grip,
        "geom",
        name="pin",
        type="box",
        size=".006 .006 .042",
        pos="0 0 .031",
        mass=".075",
        rgba=".88 .49 .13 1",
        friction=".24 .003 .0001",
    )
    E.SubElement(grip, "site", name="tip", pos="0 0 .073", size=".0003")
    x, y, k, b = layouts[i]
    slot = E.SubElement(world, "body", name="slot", pos=vec([x, y, 0.90]))

    def box(parent, name, p, h, ang=0, axis="y", color=".17 .43 .54 1"):
        a = np.zeros(3)
        a["xyz".index(axis)] = ang
        E.SubElement(
            parent,
            "geom",
            type="box",
            name=name,
            pos=vec(np.array(p) * 0.001),
            size=vec(np.array(h) * 0.001),
            quat=vec(np.roll(Rotation.from_rotvec(a).as_quat(), 1)),
            friction=".25 .002 .0001",
            solref=".024 1",
            solimp=".7 .9 .001",
            rgba=color,
        )

    for j in [-1, 1]:
        box(slot, "x" + str(j), [j * 18, 0, -24], [5, 20, 24])
        box(slot, "y" + str(j), [0, j * 14, -24], [13, 5, 24])
        box(slot, "leadX" + str(j), [j * 16, 0, 3], [1, 19, 4], j * 0.55)
        box(slot, "leadY" + str(j), [0, j * 12, 3], [13, 1, 4], -j * 0.55, "x")
    pad = E.SubElement(slot, "body", name="pad")
    E.SubElement(
        pad,
        "joint",
        name="support",
        type="slide",
        axis="0 0 1",
        stiffness="6500",
        damping="32",
        armature=".06",
    )
    box(pad, "seat", [0, 0, -60], [12.9, 8.9, 13])
    leaf = E.SubElement(slot, "body", name="leaf", pos=vec([s * (b + 2) * 0.001, 0, -0.018]))
    E.SubElement(
        leaf,
        "joint",
        name="bend",
        type="slide",
        axis="0 0 1",
        stiffness=str(k),
        armature=".04",
        damping="14",
    )
    E.SubElement(
        leaf,
        "joint",
        name="flex",
        type="slide",
        axis="1 0 0",
        stiffness="3200",
        armature=".04",
        damping="18",
    )
    E.SubElement(
        leaf,
        "geom",
        type="capsule",
        fromto="0 -.006 0 0 .006 0",
        size=".002",
        name="guide",
        solref=".008 1",
        solimp=".95 .98 .0005",
        friction=".18 .002 .0001",
        rgba=".4 .4 .4 1",
    )
    E.SubElement(
        world,
        "camera",
        name="test",
        pos=vec([x + 0.18, y - 0.38, 1.03]),
        xyaxes=".904 .428 0 -.105 .22 .971",
        fovy="24",
    )
    return E.tostring(root, encoding="unicode")


def panel():
    import random

    rng = random.Random(602311)
    return {
        i: tuple(
            round(rng.uniform(low, high), 6)
            for low, high in [(-0.17, -0.11), (-0.24, -0.17), (2100, 2700), (1.3, 1.8)]
        )
        for i in range(1800, 1896)
    }


layouts = panel()


@lru_cache(maxsize=1)
def init(i, s, dt=0.002):
    m = mj.MjModel.from_xml_string(build(i, s, dt))
    d = mj.MjData(m)
    x, y, *_ = layouts[i]
    origin = np.array([x, y, 0.9])
    d.qpos[7:9] = [0.012, -0.012]
    d.ctrl[7:] = d.qpos[7:9]
    site = m.site("tip").id

    def fit(q):
        d.qpos[:7] = q
        mj.mj_forward(m, d)
        return np.r_[
            d.site_xpos[site] - origin - [0, 0, 0.012],
            (d.site_xmat[site].reshape(3, 3) - R).ravel() * 0.15,
        ]

    sol = least_squares(
        fit, [0, 0.2, 0, -2.6, 0, 2.94, 0.785], bounds=m.jnt_range[:7].T, gtol=1e-12
    )
    assert np.linalg.norm(fit(sol.x)) < 1e-6, sol
    m.body_gravcomp[m.body("pad").id] = 1
    m.body_gravcomp[m.body("leaf").id] = 1
    return m, d, site, origin


class Trial:
    def __init__(self, i, s, dt=0.002):
        self.m, d, self.site, self.o = init(i, s, dt)
        self.d = copy.copy(d)
        self.dt = dt
        self.J = np.zeros((6, self.m.nv))
        self.f = np.zeros(6)
        self.lines = []
        self.fix = set(
            j
            for j in range(self.m.ngeom)
            if self.m.geom_bodyid[j]
            in [self.m.body("slot").id, self.m.body("leaf").id, self.m.body("pad").id]
        )
        self.pin = self.m.geom("pin").id
        self.seat = self.m.geom("seat").id
        self.ft = self.m.site("gripper0_right_ft_frame").id

    def step(self, x, z):
        m, d = self.m, self.d
        site = self.site
        J = self.J
        mj.mj_step1(m, d)
        p = (d.site_xpos[site] - self.o) * 1000
        mj.mj_jacSite(m, d, J[:3], J[3:], site)
        a = R @ d.site_xmat[site].reshape(3, 3).T
        err = np.array(
            [
                (x - p[0]) * 2.5,
                -p[1] * 2.5,
                (z - p[2]) * 2.5,
                65 * (a[2, 1] - a[1, 2]),
                65 * (a[0, 2] - a[2, 0]),
                65 * (a[1, 0] - a[0, 1]),
            ]
        )
        u = J.T @ (err - [190, 190, 190, 6, 6, 6] * (J @ d.qvel)) + d.qfrc_bias - 1.2 * d.qvel
        d.ctrl[:7] = u[:7]
        mj.mj_step2(m, d)
        N = seat = other = 0.0
        for j in range(d.ncon):
            c = d.contact[j]
            if c.geom1 not in self.fix and c.geom2 not in self.fix:
                continue
            mj.mj_contactForce(m, d, j, self.f)
            N += self.f[0]
            if self.seat in c.geom:
                seat += self.f[0]
            if self.pin not in c.geom:
                other += self.f[0]
        wrench = d.sensordata.reshape(2, 3) @ d.site_xmat[self.ft].reshape(3, 3).T
        self.lines.append(
            [
                d.time,
                x,
                z,
                *p,
                N,
                seat,
                other,
                d.qpos[10] * 1000,
                *wrench.ravel(),
                *d.ctrl[:7],
                *d.qpos[:7],
            ]
        )
