"""Reproduce the paired 80/90 ms transfer experiment without a rendering context."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from panda import GRAVITY, HORIZON, OFFSET, RADIUS, Panda, grade, layouts, separation

DT = 0.001
SWITCHES = (80, 90)


def cap(vector, bound):
    return vector * min(1, bound / max(1e-15, np.linalg.norm(vector)))


def reference(q, initial, switch, z):
    """Follow the standing command, reverse, then respond to the scanner."""
    active = 1 - initial
    centers = q.landings.reshape(2, 2, 2).mean(axis=1)
    # The active scanner identifies its member. The other pair must guess.
    member = z if z // 2 == active else 2 * active
    steps = round(HORIZON / DT)
    cmd = np.empty((steps + 1, 3, 2))
    p = np.zeros(2)
    v = np.zeros(2)
    goal = np.zeros(2)
    for i in range(steps + 1):
        if i == 40:
            goal = centers[initial]
        elif i == switch:
            goal = centers[active]
        elif i == 368:
            goal = q.landings[member]
        elif i == 460:
            goal = q.landings[z]
        d = goal - p
        desired = cap(d / DT, min(0.44, 0.99 * np.sqrt(8.30 * np.linalg.norm(d))))
        dv = cap(desired - v, DT * 4.15)
        cmd[i] = p, v, dv / DT
        v = v + dv
        p = p + DT * v
    return cmd


def refine(cmd, factor):
    """Keep the original controller ticks and interleave constant-acceleration steps."""
    if factor == 1:
        return cmd
    finer = np.empty(((len(cmd) - 1) * factor + 1, 3, 2))
    finer[::factor] = cmd
    for j in range(1, factor):
        t = DT * j / factor
        finer[j::factor] = cmd[:-1]
        finer[j::factor, 1] += cmd[:-1, 2] * t
        finer[j::factor, 0] += cmd[:-1, 1] * t + cmd[:-1, 2] * (0.5 * t * t)
    return finer


def clearance(q, command, z, dt):
    """Minimum signed distance in mm between the nominal bracket and neighbor."""
    neighbor = z ^ 1
    t = np.arange(len(command)) * dt
    xyz = np.empty((len(t), 3))
    xyz[:, :2] = (
        q.landings[neighbor] + (t - q.fall)[:, None] * q.velocities[neighbor] - command[:, 0]
    )
    xyz[:, 2] = GRAVITY / 2 * (q.fall**2 - t * (t + dt))
    lo = np.array([-0.008, q.aperture + 0.006, -0.014])
    hi = np.array([0.008, OFFSET, -0.002])
    distance = np.linalg.norm(np.maximum(np.maximum(lo - xyz, xyz - hi), 0), axis=1)
    return float(1000 * (distance.min() - RADIUS))


def evaluate(job):
    q, factor = job
    dt = DT / factor
    margins = [separation(q, dt, cut) for cut in (0.368, 0.460)]
    if min(margins) <= 1e-6:
        raise ValueError("Cannot certify separation of the required pairs")
    arm = Panda(q, dt)
    # Dimensions are initial direction, transfer time, target, bracket condition.
    passed = np.zeros((2, 2, 4, 2), dtype=int)
    hit = np.zeros((2, 2, 2), dtype=bool)
    gap = np.zeros_like(hit, dtype=float)
    for initial in range(2):
        active = 1 - initial
        for t, switch in enumerate(SWITCHES):
            plans = [refine(reference(q, initial, switch, z), factor) for z in range(4)]
            for member in range(2):
                z = 2 * active + member
                gap[initial, t, member] = clearance(q, plans[z], z, dt)
            traces = []
            for z, plan in enumerate(plans):
                on = arm.roll(plan)
                off = arm.roll(plan, filtered=True)
                contact = np.flatnonzero(on.bracket.any(axis=1))
                if off.bracket.any():
                    raise ValueError("Contact occurred on a disabled bracket")
                if len(contact) and contact[0] < 460 * factor:
                    raise ValueError("Unexpected bracket contact before identity")
                on.check_prefix(off, contact[0] if len(contact) else len(plan))
                traces.append((on, off))
                for condition, trace in enumerate((on, off)):
                    passed[initial, t, z, condition] = not grade(q, arm.model, trace, z)
                if z // 2 == active:
                    hit[initial, t, z % 2] = on.bracket[:, z ^ 1].any()
            for condition in range(2):
                for z in (1, 2, 3):
                    traces[0][condition].check_prefix(traces[z][condition], 368 * factor)
                first = 2 * initial
                traces[first][condition].check_prefix(traces[first + 1][condition], 460 * factor)
    return passed, hit, gap, margins


def interval(values, draws):
    means = values[draws].mean(axis=1)
    lo, lower, hi = np.percentile(means, [2.5, 5, 97.5])
    return dict(mean=values.mean(), interval95=[lo, hi], lower95=lower)


def summarize(results, factor):
    passed, hit, gap, margins = map(np.stack, zip(*results))
    count = len(results)
    rates = passed.mean(axis=(1, 3))
    pred = gap <= 0
    # Both hypothetical active members are known from the layout. The rule
    # chooses once for both, before the scanner reveals which is requested.
    worst = gap.min(axis=3)
    wait = (worst[:, :, 0] <= 0) & (worst[:, :, 1] > worst[:, :, 0])
    chosen = np.where(wait, passed[:, :, 1, :, 0].mean(2), passed[:, :, 0, :, 0].mean(2)).mean(1)
    normal = rates[:, 1, 0] - rates[:, 0, 0]
    filtered = rates[:, 1, 1] - rates[:, 0, 1]
    result = dict(
        step_ms=1 / factor,
        layouts=count,
        simulations=int(passed.size),
        branches_per_condition=8 * count,
        min_cross_group_margin_m=margins[:, 0].min(),
        min_identity_margin_m=margins[:, 1].min(),
        collision_prediction=dict(
            active_branches=int(hit.size),
            tp=int((pred & hit).sum()),
            tn=int((~pred & ~hit).sum()),
            fp=int((pred & ~hit).sum()),
            fn=int((~pred & hit).sum()),
        ),
        rule=dict(chose_90=int(wait.sum()), decisions=int(wait.size), completion=chosen.mean()),
    )
    for t, switch in enumerate(SWITCHES):
        on, off = passed[:, :, t, :, 0], passed[:, :, t, :, 1]
        result[f"at_{switch}_ms"] = dict(
            intact=int(on.sum()),
            filtered=int(off.sum()),
            neighbor_hits=int(hit[:, :, t].sum()),
            gained_by_filter=int((off > on).sum()),
            lost_by_filter=int((off < on).sum()),
        )
    if count > 1:
        draws = np.random.default_rng(91580431).integers(count, size=(20000, count))
        measures = dict(
            intact_gain=normal,
            filtered_gain=filtered,
            interaction=normal - filtered,
            rule_minus_80=chosen - rates[:, 0, 0],
            rule_minus_90=chosen - rates[:, 1, 0],
        )
        result["paired"] = {name: interval(value, draws) for name, value in measures.items()}
        result["joint_test"] = all(
            bool(result["paired"][k]["lower95"] > 0) for k in ("intact_gain", "interaction")
        )
    return result


def check(result, factor):
    # Each tuple gives intact completion, filtered completion and neighbor
    # collisions at 80 ms, then the same three counts at 90 ms.
    expected = {
        1: (911, 1223, 316, 1227, 1261, 34),
        2: (908, 1220, 316, 1226, 1259, 33),
        4: (908, 1220, 316, 1227, 1259, 32),
    }
    reference_counts = expected[factor] if result["layouts"] == 320 else (3, 4, 1, 4, 4, 0)
    observed = tuple(
        result[f"at_{t}_ms"][field]
        for t in SWITCHES
        for field in ("intact", "filtered", "neighbor_hits")
    )
    collision = result["collision_prediction"]
    if observed != reference_counts or collision["fp"] or collision["fn"]:
        raise SystemExit(
            f"Counts differ from the reference run. Expected {reference_counts}, got {observed}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--smoke", action="store_true", help="Check the first layout")
    size.add_argument("--full", action="store_true", help="Run all 320 layouts")
    parser.add_argument("--all-steps", action="store_true", help="Also check 0.5 and 0.25 ms")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    count = 320 if args.full else 1
    context = ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext()
    with context as pool:
        execute = pool.map if pool else map
        for factor in (1, 2, 4) if args.all_steps else (1,):
            results = list(execute(evaluate, ((q, factor) for q in layouts(count))))
            report = summarize(results, factor)
            print(json.dumps(report, sort_keys=True), flush=True)
            check(report, factor)


if __name__ == "__main__":
    main()
