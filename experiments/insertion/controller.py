"""Reference continuation and terminal monitor for the paired insertion experiment."""

import numpy as np

DESCENT = [(0, 0, 12), (0.72, 0, -24), (1.22, 0, -49)]


def line(t, points):
    for (t0, x, z), (t1, y, h) in zip(points, points[1:]):
        if t < t1:
            f = (t - t0) / (t1 - t0)
            return x + f * (y - x), z + f * (h - z)
    return points[-1][1:]


def follow(arm, start, stop, x0, z0, x, dt):
    st = round(0.01 / dt)
    t = start * 0.01
    z = max(-23, z0)
    turn = t + max(0.12, (z - z0) / 110, abs(x - x0) / 50)
    path = [(t, x0, z0), (turn, x, z), (turn + (z + 49) / 72, x, -49)]
    u, v = x0, z0
    ctl = []
    for j in range(start, stop):
        p, b = arm.lines[-1], arm.lines[-1 - st]
        nx, nz = line((j * st) * dt + 0.01, path)
        g = max(0.0, min(1.0, (-p[5] - 24) / 10))
        vx = (p[3] - b[3]) / 0.01
        vz = (p[5] - b[5]) / 0.01
        nx = min(6, max(-6, nx - 0.04 * vx * g))
        nz = min(12, max(-49, nz - 0.16 * vz * g))
        nx = u + min(0.5, max(-0.5, nx - u))
        nz = v + min(1.1, max(-1.1, nz - v))
        for h in range(st):
            arm.step(u + (nx - u) * (h / st), v + (nz - v) * (h / st))
        u, v = nx, nz
        ctl.append((j, u, v, g, vx, vz))
    return u, v, ctl


def waiting(arm, at, end, z0, kind, dt):
    st = round(0.01 / dt)
    if kind not in ("continue", "hold"):
        raise ValueError(kind)

    def cmd(t):
        return line(t, DESCENT)[1] if kind == "continue" else z0

    for j in range(st * at, st * end):
        arm.step(0, cmd(j * dt))
    return cmd(end * 0.01)


def grade(b, dt, T):
    a = b[: round(T / dt)]
    h = a[-round(0.15 / dt) :]
    ok = a[:, 6].max() <= 50 and a[:, 8].max() <= 0.1
    stable = h[:, 7].min() >= 0.5 and h[:, 5].max() <= -47 and np.ptp(h[:, 3:6], axis=0).max() < 0.6
    return dict(
        safe=bool(ok),
        stable=bool(stable),
        passed=bool(ok and stable),
        peak=a[:, 6].max(),
        minseat=h[:, 7].min(),
        range_mm=np.ptp(h[:, 3:6], axis=0).max(),
        min_depth=-h[:, 5].max(),
    )
