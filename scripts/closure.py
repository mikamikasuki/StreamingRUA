"""Recompute Figure 9 from projected mouth coordinates and free flight."""

import csv
from functools import lru_cache
from math import hypot, pi, sin, sqrt
from pathlib import Path
from statistics import median

from srua.windows import MotionLimits

DATA = Path(__file__).resolve().parents[1] / "data"
LIMITS = MotionLimits(dt=0.001, speed=0.45, acceleration=4.6)


def rows(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def entries(layout, z):
    """Necessary mouth box at each permissible free-flight entry time, SI."""
    r = GEOMETRY[layout, z]
    c = r["half_width"] - 0.017
    tilt = 2 * sin(pi / 120) * sqrt(2 * c * c + 0.008**2) + 1e-7
    candidates = {}
    for tick in range(369, 821):
        t = tick * LIMITS.dt
        h = 9.81 / 2 * (r["tau"] ** 2 - t * (t + LIMITS.dt))
        if -0.013 - tilt <= h <= 0.005 + tilt:
            htime = t - r["tau"]
            candidates[tick] = (r["x"] + htime * r["vx"], r["y"] + htime * r["vy"], c + tilt)
    return candidates


GEOMETRY = {
    (r["layout"], int(r["target"])): {k: float(v) for k, v in r.items()} for r in rows("goals")
}


@lru_cache(None)
def scanner_cut(layout, side):
    """First tick when a common prefix cannot preserve two within-pair entries."""
    pairs = []
    for i, (x, y, r) in entries(layout, 2 * side).items():
        for j, (u, v, s) in entries(layout, 2 * side + 1).items():
            gap = hypot(max(0, abs(x - u) - r - s), max(0, abs(y - v) - r - s))
            pairs.append((min(i, j), gap - abs(i - j) * LIMITS.dt * LIMITS.speed))
    for t in range(368, 461):
        # Relative speed of two suffixes from the same state grows at most
        # twice as fast as a single clipped ramp. The later arrival gets
        # another speed-limited interval already deducted from the gap.
        if all(g - 2 * LIMITS.advance(0.0, entry - t) > 1e-6 for entry, g in pairs):
            return t
    raise ValueError("No separation by final disclosure")


def check_embargo():
    """Withhold the identity of the active scanner through tick 268."""
    from itertools import combinations

    for i in range(32):
        for t in [268, 368, 460]:
            separated = []
            for a, b in combinations(range(4), 2):
                if t < 460 and a // 2 == b // 2:
                    continue
                margins = []
                for e, (x, y, r) in entries(str(i), a).items():
                    for f, (u, v, s) in entries(str(i), b).items():
                        dist = hypot(max(0, abs(x - u) - r - s), max(0, abs(y - v) - r - s))
                        spread = 2 * LIMITS.advance(0.0, min(e, f) - t)
                        margins.append(dist - spread - LIMITS.speed * abs(e - f) * LIMITS.dt)
                separated.append(min(margins) > 1e-6)
            if not (any(separated) if t == 268 else all(separated)):
                raise ValueError(f"Unverified geometric ceiling, layout {i}, tick {t}")


def verify():
    cuts = {}
    for r in rows("positions"):
        side = int(r["side"])
        sign = 2 * side - 1
        p = [sign * float(r[f"x{i}"]) for i in range(369)]
        lost = []
        for z in [2 * side, 2 * side + 1]:
            need = {i: sign * x - radius for i, (x, _, radius) in entries(r["layout"], z).items()}
            tick = LIMITS.first_exclusion(p, need)
            if tick is not None:
                lost.append(tick)
        cuts[r["prefix"]] = (r["layout"], side, min(lost))
    updates = {r["n"]: r for r in rows("updates")}
    windows = {k: [] for k in ("run", "brake", "gate", "model", "scan")}
    seen = set()
    for link in rows("links"):
        n, mode = link["n"], link["mode"]
        trial = updates[n]
        layout, side, tick = cuts[link["prefix"]]
        if (
            (n, mode) in seen
            or layout != trial["idx"]
            or side == int(trial["a"])
            or tick != int(trial["cut_" + mode])
        ):
            raise ValueError(f"Exclusion mismatch for {n} {mode}")
        seen.add((n, mode))
        windows[mode].append(tick - 80)
    for trial in updates.values():
        width = scanner_cut(trial["idx"], int(trial["j"])) - 368
        if width != int(trial["scan_ms"]):
            raise ValueError("Within-scanner separation mismatch")
        windows["scan"].append(width)
    if any(len(v) != 512 for v in windows.values()):
        raise ValueError("Incomplete design")
    return windows


if __name__ == "__main__":
    for mode, times in verify().items():
        print(f"{mode:6}  {min(times):3} to {max(times):3} ms    median {median(times):5.1f} ms")
