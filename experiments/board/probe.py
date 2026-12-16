"""Vertical probe on a multi-bank test fixture. Locations in mm, controls in SI.
The goal is used to grade a physical endpoint, never to change the world.
"""

import logging
import xml.etree.ElementTree as ET
from copy import copy
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

FLIP = np.diag([1.0, -1.0, -1.0])
PROBE = 0.177
T1 = 1200
T2 = 1830
SEAT = 2350
END = 2450


def vec(a):
    return " ".join(map(str, a))


def mul(k, a, b):
    """Multiply field elements, using the basis 1, u with u² = u + 1 for k = 4."""
    if k < 4:
        return (a * b) % k
    return [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]][a][b]


def label(k, h, z):
    x, y = divmod(z, k)
    return x if h == k else (y ^ mul(k, h, x) if k == 4 else (y - mul(k, h, x)) % k)


def geometry(k, q):
    """Yield bank, row, goal and the cell and pad centers in millimetres."""
    x, y, z, dx, dy, p = q
    for h in range(k + 1):
        for g in range(k * k):
            r = label(k, h, g)
            u, v = divmod(g, k)
            xc = (h - k / 2) * dx
            yc = (r - (k - 1) / 2) * dy
            yield h, r, g, xc, yc, xc + (u - (k - 1) / 2) * p, yc + (v - (k - 1) / 2) * p


def height(k, HX):
    return HX if isinstance(HX, tuple) else (HX,) * (k + 2)


def config(k, m):
    if m == 0:
        return (135.0,) * (k + 2), 5.0, "late_row"
    return tuple(61.0 if 1 <= j < m else 135.0 for j in range(k + 2)), 61.0, m


@lru_cache(maxsize=1)
def panda_table():
    """Generate a Panda table scene using assets from the installed robosuite."""
    previous = logging.root.manager.disable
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
            return env.model.get_xml()
        finally:
            env.close()
    finally:
        logging.disable(previous)


def specimen(k, q, HX, HY, us):
    root = ET.ElementTree(ET.fromstring(panda_table()))
    world = root.find("worldbody")
    world.remove(world.find("body[@name='Door_main']"))
    root.find("option").set("timestep", str(us * 1.0e-6))
    tool = world.find(".//body[@name='gripper0_right_eef']")
    ET.SubElement(
        tool,
        "geom",
        name="rod",
        type="capsule",
        fromto=vec([0, 0, 0, 0, 0, PROBE - 0.009]),
        size=".00125",
        mass=".034",
        rgba=".12 .26 .32 1",
    )
    plunger = ET.SubElement(tool, "body", name="spring", pos=vec([0, 0, PROBE]), gravcomp="1")
    ET.SubElement(
        plunger,
        "joint",
        name="slide",
        axis="0 0 1",
        type="slide",
        stiffness="1200",
        damping="4",
        range="-.005 .002",
        armature=".003",
    )
    ET.SubElement(
        plunger,
        "geom",
        name="tip",
        type="sphere",
        size=".0015",
        mass=".007",
        rgba="1 .42 .1 1",
        solref=".008 1",
    )
    ET.SubElement(
        plunger,
        "geom",
        name="stem",
        type="capsule",
        fromto="0 0 -.011 0 0 -.001",
        size=".00085",
        mass=".0004",
        rgba=".80 .57 .31 1",
    )
    ET.SubElement(tool, "site", name="probe", pos=vec([0, 0, PROBE]), size=".0001")
    part = ET.SubElement(world, "body", name="testbed", pos=vec(q[:3]))

    def box(n, x, y, w, d, z, h, rgba):
        ET.SubElement(
            part,
            "geom",
            type="box",
            name=n,
            pos=vec([x * 0.001, y * 0.001, (z + h) * 0.0005]),
            size=vec([w * 0.0005, d * 0.0005, (h - z) * 0.0005]),
            rgba=rgba,
            solref=".008 1",
        )

    box("substrate", 0, 0, 290, 216, -13, -6, ".13 .17 .20 1")
    for j in range(k + 2):
        box(
            "bank" + str(j),
            (j - (k + 1) / 2) * q[3],
            0,
            4,
            216,
            -6,
            height(k, HX)[j],
            ".18 .42 .51 1",
        )
    for j in range(k + 1):
        box("row" + str(j), 0, (j - k / 2) * q[4], 290, 4, -6, HY, ".5 .64 .69 1")
    for h, r, g, _, __, xx, yy in geometry(k, q):
        ET.SubElement(
            part,
            "geom",
            name=f"pad{h}_{g}",
            type="cylinder",
            pos=vec([xx * 0.001, yy * 0.001, -0.00375]),
            size=".00265 .00225",
            rgba=vec([0.94, 0.48 + 0.12 * (g % k), 0.12 + 0.17 * (g // k), 1]),
            solref=".008 1",
            friction=".5 .001 .0001",
        )
    return ET.tostring(root.getroot(), encoding="unicode")


@lru_cache(3)
def init(k, q, HX, HY, us):
    m = mj.MjModel.from_xml_string(specimen(k, q, HX, HY, us))
    d = mj.MjData(m)
    site = m.site("probe").id
    if m.joint(7).name != "slide":
        raise ValueError("Unexpected Panda joint order")
    d.qpos[8:10] = [0.018, -0.018]
    d.ctrl[7:] = d.qpos[8:10]
    target = np.array(q[:3]) + [0, 0, 0.161]

    def cost(w):
        d.qpos[:7] = w
        mj.mj_forward(m, d)
        return np.r_[
            d.site_xpos[site] - target, 0.15 * (d.site_xmat[site].reshape(3, 3) - FLIP).ravel()
        ]

    sol = least_squares(
        cost, [0.2, 0.35, -0.5, -2.45, 0.46, 2.74, 1.66], bounds=m.jnt_range[:7].T, gtol=1e-12
    )
    if not np.linalg.norm(cost(sol.x)) < 1.0e-6:
        raise ValueError("Initial probe pose is unreachable")
    mj.mj_forward(m, d)
    pads = {m.geom(f"pad{h}_{g}").id: (h, r, g, x, y) for h, r, g, _, __, x, y in geometry(k, q)}
    return m, d, site, pads


def smooth(t, x, begin, end):
    u = np.clip((t - begin) / (end - begin), 0, 1)
    v = 1e3 / (end - begin)
    return np.array(
        [
            x * u**3 * (10 - 15 * u + 6 * u * u),
            x * v * 30 * u * u * (1 - u) ** 2,
            x * v * v * 60 * u * (1 - u) * (1 - 2 * u),
        ]
    ).T


def descent(t):
    # Trapezoid with linear ramp into and out of the stroke; position relative to pad contact.
    # Start, accelerate for 120 ms around 510, decelerate for 100 ms around 2280.
    v = 162.0 / (2280 - 510)
    z = np.full_like(t, 161.0)
    dz = np.zeros_like(t)
    dd = np.zeros_like(t)
    for a, b, s in [(450, 570, -1), (2230, 2330, 1)]:
        u = np.clip(t - a, 0, b - a)
        z += s * v * (u * u / (2 * (b - a)) + np.maximum(t - b, 0))
        dz += s * v * u / (b - a) * 1000
        dd += s * v / (b - a) * 1e6 * ((t >= a) & (t < b)).astype(float)
    return np.c_[z, dz, dd]


def plan(q, k, h, r, g, us, style):
    t = np.arange(END * 1000 // us + 1) * us / 1000.0
    # Allows counterfactual commands to any physical coordinate; no hidden validity table.
    bx = (h - k / 2) * q[3]
    ry = (r - (k - 1) / 2) * q[4]
    u, v = divmod(g, k)
    ex = (u - (k - 1) / 2) * q[5]
    ey = (v - (k - 1) / 2) * q[5]
    X = smooth(t, bx, 0, 840)
    if isinstance(style, int):
        x0 = ((style - 1) / 2 - k / 2) * q[3] if h < style else bx
        X = smooth(t, x0, 0, 840) + smooth(t, bx - x0, T1, 1630)
    Y = (
        smooth(t, ry, T1, 1610)
        if style != "late_row"
        else smooth(t, (-22.0 if k == 4 else 0.0), T1, 1610)
    )
    if style == "late_row" and h == 0 and k == 4:
        X += smooth(t, 9.0, T1, 1610)
        ex -= 9.0
    X += smooth(t, ex, T2, (2240 if style == "late_row" else 2150))
    Y += smooth(
        t,
        ey + (ry + (22.0 if k == 4 else 0.0) if style == "late_row" else 0),
        T2,
        (2240 if style == "late_row" else 2150),
    )
    return np.stack((X, Y, descent(t)), axis=1) * 0.001


class Probe:
    """Torque-controlled probe. Each integration returns a sampled trace.

    Columns 0:3 store the tip position in mm, 3:24 the arm angles, speeds and
    torques, 24:30 the commanded position and measured site velocity, 30 the
    downward axis cosine, 31 the pad id, 32:35 the total normal load, invalid
    contacts and pad load, 35 the contact count and 36:39 the auxiliary joints.
    """

    def __init__(self, k, q, HX, HY, us):
        self.m, d, self.site, self.pads = init(k, q, HX, HY, us)
        self.d = copy(d)
        self.q = q
        self.us = us
        self.J = np.zeros((6, self.m.nv))
        self.D = self.J.copy()
        self.M = np.zeros((self.m.nv, self.m.nv))
        self.body = self.m.site_bodyid[self.site]
        self.tip = self.m.geom("tip").id
        self.fx = np.zeros(6)
        self.origin = np.array(q[:3])
        self.parts = set(np.flatnonzero(self.m.geom_bodyid == self.m.body("testbed").id))
        self.k = k
        self.HX = height(k, HX)
        self.HY = HY

    def segment(self, prog, lo, hi, last=False):
        """Advance [lo, hi), also sampling the final pose for the last segment."""
        d, m, J, D, M, s = self.d, self.m, self.J, self.D, self.M, self.site
        body = self.body
        rows = np.zeros((hi - lo + int(last), 39))
        for offset in range(len(rows)):
            i = lo + offset
            row = rows[offset]
            mj.mj_step1(m, d)
            p = d.site_xpos[s]
            Q = d.site_xmat[s].reshape(3, 3)
            mj.mj_jacSite(m, d, J[:3], J[3:], s)
            mj.mj_jacDot(m, d, D[:3], D[3:], p, body)
            mj.mj_fullM(m, M, d.qM)
            e = J @ d.qvel
            e[:3] -= prog[i, :, 1]
            a = np.empty(6)
            a[:3] = (prog[i, :, 0] + self.origin - p) * 4900 + prog[i, :, 2]
            q = FLIP @ Q.T
            a[3:] = np.array([q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1]]) * 1800
            j = J[:, :7]
            u = -7 * d.qvel[:7]
            sol = u + j.T @ np.linalg.solve(
                j @ j.T + np.eye(6) * 1.0e-6, a - 132 * e - D @ d.qvel - j @ u
            )
            tor = M[:7, :7] @ sol + d.qfrc_bias[:7] - d.qfrc_passive[:7]
            d.ctrl[:7] = tor
            row[:3] = (d.geom_xpos[self.tip] - self.origin) * 1000
            row[3:10] = d.qpos[:7]
            row[10:17] = d.qvel[:7]
            row[17:24] = tor
            row[24:27] = prog[i, :, 0] * 1000
            row[27:30] = J[:3] @ d.qvel
            row[36:39] = d.qpos[7:10]
            row[30] = Q[2, 2]
            row[31] = -1
            if i == len(prog) - 1:
                break
            mj.mj_step2(m, d)
            for c in range(d.ncon):
                a, b = map(int, d.contact[c].geom)
                if a not in self.parts and b not in self.parts:
                    continue
                if b not in self.parts:
                    a, b = b, a
                mj.mj_contactForce(m, d, c, self.fx)
                row[32] += self.fx[0]
                if a != self.tip or b not in self.pads or row[31] not in (-1, b):
                    row[33] += 1
                else:
                    row[31] = b
                    row[34] += self.fx[0]
            row[35] = d.ncon
        return rows


def assess(z, x):
    """Grade the measured trajectory without access to the requested address."""
    us = z.us
    d = us * 1.0e-6
    t = SEAT * 1000 // us
    pads = z.pads
    geom = np.unique(x[:, 31])
    touch = [int(a) for a in geom if a != -1]
    intended = touch[0] if len(touch) == 1 else None
    h, r, g, px, py = pads[intended] if intended is not None else (-1, -1, -1, 1000, 1000)
    vel = np.abs(np.diff(x[:, :3], axis=0) / d * 0.001)
    adj = np.max(np.abs(x[t:, :2] - [px, py]))
    k = z.k
    offx = np.abs(x[:, 0, None] - (np.arange(k + 2) - (k + 1) / 2) * z.q[3]) - 2
    offy = np.abs(x[:, 1, None] - (np.arange(k + 1) - k / 2) * z.q[4]) - 2
    margin = min(
        np.maximum(offx, x[:, 2, None] - np.asarray(z.HX)).min(),
        np.maximum(offy, x[:, 2, None] - z.HY).min(),
    )
    flags = dict(
        wall=(margin > 0),
        slide=np.all(x[:, 36:39] >= z.m.jnt_range[7:, 0])
        and np.all(x[:, 36:39] <= z.m.jnt_range[7:, 1]),
        workspace=(
            np.abs(x[:, 0]).max() < 143 and np.abs(x[:, 1]).max() < 106 and x[:, 2].min() >= -1.0
        ),
        speed=(vel[:, 0].max() <= 0.5 and vel[:, 1].max() <= 0.5 and vel[:, 2].max() <= 0.110),
        dose=(x[:, 32].max() <= 12),
        clear=(x[:, 33].sum() == 0),
        unique=intended is not None,
        seat=(
            np.all(x[t:-1, 31] == intended)
            and x[t:-1, 34].min() >= 0.15
            and adj <= 1.75
            and x[t:, 2].max() <= 0.4
        ),
        joint=np.all(x[:, 3:10] >= z.m.jnt_range[:7, 0])
        and np.all(x[:, 3:10] <= z.m.jnt_range[:7, 1]),
        motors=np.all(abs(x[:, 10:17]) <= np.array([2.17] * 4 + [2.61] * 3)),
        upright=x[:, 30].max() <= -np.cos(np.pi / 60),
    )
    return dict(
        winner=g if all(flags.values()) else -1,
        physical_pad=g,
        winning_bank=h,
        winning_row=r,
        issue=",".join(k for k, v in flags.items() if not v),
        margin=margin,
        vz=vel[:, 2].max(),
        vh=vel[:, :2].max(),
        min_z=x[:, 2].min(),
        force=x[:, 32].max(),
        seating_force=x[t:-1, 34].min(),
        alignment=adj,
        worst_tilt=x[:, 30].max(),
        joint_speed=np.max(abs(x[:, 10:17])),
        contacts=int(x[:, 33].sum()),
        saturation=np.max(abs(x[:, 17:24]) / [80, 80, 80, 80, 80, 12, 12]),
    )
