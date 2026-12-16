"""Verify the shared motions and physical contacts on the Panda test board."""

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import copy

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
from probe import SEAT, T1, T2, Probe, assess, config, geometry, plan
from scipy.stats import beta


def placements(n):
    rng = random.Random(1902873441)
    limits = (
        (-0.154, -0.130),
        (-0.192, -0.168),
        (0.844, 0.856),
        (40.0, 44.0),
        (39.0, 42.0),
        (6.6, 7.3),
    )
    for _ in range(n):
        yield tuple(round(rng.uniform(low, high), 7) for low, high in limits)


def integration(arm):
    kind = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(arm.m, kind))
    mj.mj_getState(arm.m, arm.d, state, kind)
    return state.tobytes()


def shared(arm, cache, key, path, lo, hi):
    """Integrate a common segment once, checking every subsequent branch."""
    commands = path[lo:hi]
    before = integration(arm)
    if key not in cache:
        trace = arm.segment(path, lo, hi)
        cache[key] = before, commands.copy(), trace, copy(arm.d), integration(arm)
    initial, program, trace, data, final = cache[key]
    # Exact numerical equality permits signed zero in reference coordinates.
    if before != initial or not np.array_equal(commands, program):
        raise ValueError("A shared motion depends on a future report")
    arm.d = copy(data)
    if integration(arm) != final:
        raise ValueError("Integration state changed when copying a branch")
    return trace, program


def setting(i, q, k, m, us):
    """Run every pad on a single fixture with a single integration step."""
    hx, hy, style = config(k, m)
    if not (
        0.4 + 0.11 * (SEAT - T1) < 135 and 0.4 + 0.11 * (SEAT - T2) < 61 and 0.5 * us / 1000 < 4
    ):
        raise ValueError("The stroke and step bounds do not imply lock")
    arm = Probe(k, q, hx, hy, us)
    initial = copy(arm.d)
    first, second = {}, {}
    t1, t2 = T1 * 1000 // us, T2 * 1000 // us
    for h, row, g, cx, cy, x, y in geometry(k, q):
        if not (
            abs(x - cx) + 1.75 + 2 < q[3] / 2
            and abs(y - cy) + 1.75 + 2 < q[4] / 2
            and abs(x) + 1.75 < 143
            and abs(y) + 1.75 < 106
        ):
            raise ValueError("A terminal alignment extends outside its cell")
        arm.d = copy(initial)
        path = plan(q, k, h, row, g, us, style)
        opening = 0 if h < m else h
        middle = (h, row if m else -1)
        a, pa = shared(arm, first, opening, path, 0, t1)
        b, pb = shared(arm, second, middle, path, t1, t2)
        c = arm.segment(path, t2, len(path) - 1, last=True)
        trace = np.vstack((a, b, c))
        if not np.isfinite(trace).all():
            raise ValueError("Nonfinite trajectory")
        # Replay the actual shared command sequence on the fixed audit subset.
        replay = i < 2 and (h, g) == ((i + m) % (k + 1), (m + i * k) % (k * k))
        if replay:
            tape = np.vstack((pa, pb, path[t2:]))
            arm.d = copy(initial)
            raw = arm.segment(tape, 0, len(tape) - 1, last=True)
            if raw.tobytes() != trace.tobytes():
                raise ValueError("Branched and continuous integrations differ")
        measured = assess(arm, trace)
        hit = (measured["winning_bank"], measured["winning_row"], measured["winner"])
        yield (k, m, h, row, g), hit == (h, row, g), measured, replay

    expected = (k + 2 - max(1, m), (k + 1) * (k if m else 1))
    if (len(first), len(second)) != expected:
        raise ValueError("Incomplete set of shared motions")


def evaluate(job):
    i, q, us, smoke = job
    settings = [(2, 1)] if smoke else [(k, m) for k in (2, 3, 4) for m in [*range(1, k + 2), 0]]
    rows = [record for k, m in settings for record in setting(i, q, k, m, us)]
    if len(rows) != (12 if smoke else 708):
        raise ValueError("Incomplete endpoint set")
    first = {(k, m, 0 if h < m else h) for (k, m, h, _, _), *_ in rows}
    second = {(k, m, h, row if m else -1) for (k, m, h, row, _), *_ in rows}
    grades = [entry[2] for entry in rows]
    return dict(
        placement=i,
        paths=len(rows),
        prefixes_at_1200_ms=len(first),
        prefixes_at_1830_ms=len(second),
        replays=sum(v[3] for v in rows),
        failures=[
            dict(address=address, issue=v["issue"] or "wrong address")
            for address, success, v, _ in rows
            if not success
        ],
        minimum_load_N=min(v["seating_force"] for v in grades),
        maximum_load_N=max(v["force"] for v in grades),
        minimum_wall_margin_mm=min(v["margin"] for v in grades),
        maximum_vertical_mm_s=1000 * max(v["vz"] for v in grades),
        maximum_horizontal_mm_s=1000 * max(v["vh"] for v in grades),
        maximum_command_fraction=max(v["saturation"] for v in grades),
    )


def summarize(results, us, smoke):
    n = len(results)
    passed = [v["placement"] for v in results if not v["failures"]]
    yes = len(passed)
    summary = dict(
        step_ms=us / 1000,
        placements=n,
        complete=yes,
        endpoints=sum(v["paths"] for v in results),
        prefixes_at_1200_ms=sum(v["prefixes_at_1200_ms"] for v in results),
        prefixes_at_1830_ms=sum(v["prefixes_at_1830_ms"] for v in results),
        replays=sum(v["replays"] for v in results),
        failures=[
            dict(placement=v["placement"], **error) for v in results for error in v["failures"]
        ],
    )
    for field in results[0]:
        if field.startswith(("minimum_", "maximum_")):
            statistic = min if field.startswith("minimum_") else max
            summary[field] = float(statistic(r[field] for r in results))
    if not smoke:
        summary["interval95"] = [
            beta.ppf(0.025, yes, n - yes + 1) if yes else 0,
            beta.ppf(0.975, yes + 1, n - yes) if yes < n else 1,
        ]
        if us == 1000:
            summary["one_sided_lower95"] = beta.ppf(0.05, yes, n - yes + 1) if yes else 0
            summary["primary_criterion"] = bool(summary["one_sided_lower95"] > 0.80)
    return summary, set(passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument(
        "--smoke", action="store_true", help="Four goals on the first placement, k=2, m=1"
    )
    size.add_argument("--full", action="store_true", help="All 48 placements at 1 ms")
    parser.add_argument(
        "--all-steps",
        action="store_true",
        help="Repeat up to six placements at 0.5 and 0.25 ms",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    matched = True
    common = set(range(1 if args.smoke else 6))
    context = ProcessPoolExecutor(args.workers) if args.workers > 1 else nullcontext()
    with context as pool:
        execute = pool.map if pool else map
        for us in (1000, 500, 250) if args.all_steps else (1000,):
            count = 1 if args.smoke else (48 if us == 1000 else 6)
            jobs = ((i, q, us, args.smoke) for i, q in enumerate(placements(count)))
            results = list(execute(evaluate, jobs))
            report, complete = summarize(results, us, args.smoke)
            common &= complete
            if us == 250:
                report["complete_at_all_steps"] = len(common)
            print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)
            matched &= len(complete) == count and report["replays"] == (1 if args.smoke else 30)
    if not matched:
        raise SystemExit("The reference experiment had no failed endpoints or missing replays.")


if __name__ == "__main__":
    main()
