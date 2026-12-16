"""Run one or all paired trajectories with the D6 terminal monitor."""

import argparse
import hashlib
import json
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
from controller import DESCENT, follow, grade, line, waiting
from plant import Trial, layouts

DT = 0.002
FIRST = 104
SECOND = 122
STOP = 240
STEPS = 5
MODES = ("continue", "hold")


def pair(layout=1800, sign=-1):
    """Return 1200 samples per branch, including their shared history."""
    arm = Trial(layout, sign, DT)
    for j in range(FIRST * STEPS):
        arm.step(*line(j * DT, DESCENT))
    state = copy(arm.d)
    prefix = arm.lines[:]
    original_z = line(FIRST * 0.01, DESCENT)[1]
    traces = {}
    for mode in MODES:
        arm.d = copy(state)
        arm.lines = prefix[:]
        z = waiting(arm, FIRST, SECOND, original_z, mode, DT)
        follow(arm, SECOND, STOP, 0, z, -6 * sign, DT)
        traces[mode] = np.asarray(arm.lines)
    return traces


def measure(a):
    out = grade(a, DT, 2.4)
    prior = a[: SECOND * STEPS]
    return dict(
        **out,
        breach_before=bool(np.any((prior[:, 6] > 50) | (prior[:, 8] > 0.1))),
        peak_time=float(a[a[:, 6].argmax(), 0]),
        trace_sha256=hashlib.sha256(a.astype("<f8").tobytes()).hexdigest(),
    )


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--all", action="store_true", help="Run both mirrors of all 96 placements.")
    arg.add_argument("--save", type=Path, help="Write the first pair of traces to a new NPZ file.")
    args = arg.parse_args()
    counts = dict.fromkeys(MODES, 0)
    inputs = product(layouts, [-1, 1]) if args.all else [(1800, -1)]
    for i, s in inputs:
        traces = pair(i, s)
        scores = {m: measure(t) for m, t in traces.items()}
        if i == 1800 and s == -1 and args.save:
            with args.save.open("xb") as f:
                np.savez_compressed(f, **traces)
        print(json.dumps(dict(layout=i, sign=s, **scores), allow_nan=False), flush=True)
        for m in MODES:
            counts[m] += scores[m]["passed"]
    if args.all:
        print(json.dumps(dict(paired_worlds=192, passes=counts)))
        if counts != {"hold": 192, "continue": 103}:
            raise SystemExit("The panel pass counts differ from the reference.")


if __name__ == "__main__":
    main()
