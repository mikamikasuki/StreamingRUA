"""Replay the full-duplex sessions. Section 8, Appendix O, Table 14.

python replay.py            every session: final position and last reversible moment
python replay.py word_end   one command schedule from data/streaming/duplex_replays.csv
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from plant import DATA, DT, LABELS, T, TOL, Plant, np
from common import WORKERS, layouts


def run(plant, schedule):
    while plant.tick < T:
        plant.step(schedule.get(plant.tick))
    return plant.state[:3].copy()


def recoverable(plant, snapshot, goal):
    """Try three feedback gains toward the goal from one physical state."""
    target = plant.goals[LABELS.index(goal)]
    for gain in (.5, 1., 2.):
        plant.restore(snapshot)
        while plant.tick < T:
            plant.raw_step(np.clip(gain * (target - plant.state[:3]) / .05, -1, 1))
        if np.linalg.norm(plant.state[:3] - target) <= TOL:
            return True
    return False


def session(r):
    plant = Plant(r["seed"], r["controller"])
    schedule = {a["tick"]: a["goal"] for a in r["accepted"]}
    start = plant.snapshot()
    error = float(np.abs(run(plant, schedule) - r["end"]).max())
    done = bool(np.linalg.norm(plant.state[:3] - plant.goals[LABELS.index(r["final"])]) <= TOL)
    plant.restore(start)
    last = 0.
    for tick in range(T + 1):
        here = plant.snapshot()
        if recoverable(plant, here, r["final"]):
            last = tick * DT
        plant.restore(here)
        if tick < T:
            plant.step(schedule.get(tick))
    plant.close()
    return r["layout"], r["controller"], r["kind"], last, done, error


def schedule(r):
    plant = Plant(830000 + int(r["layout"]), r["controller"])
    end = run(plant, {int(a): b for a, b in (c.split(":") for c in r["commands"].split())})
    final = FINAL[int(r["layout"])]
    distance = float(np.linalg.norm(end - plant.goals[LABELS.index(final)]))
    plant.close()
    return r["controller"], distance <= TOL, abs(distance - float(r["distance_m"]))


SESSIONS = json.loads((DATA / "duplex_sessions.json").read_text())
FINAL = {r["layout"]: r["final"] for r in SESSIONS}

if __name__ == "__main__":
    keep = set(layouts(0, 128))
    with ProcessPoolExecutor(WORKERS) as pool:
        if len(sys.argv) > 1:
            rows = [r for r in csv.DictReader(open(DATA / "duplex_replays.csv"))
                    if r["schedule"] == sys.argv[1] and r["kind"] != "none" and int(r["layout"]) in keep]
            out = list(pool.map(schedule, rows))
            for c in ("pursuit", "rolling_mpc", "streamingrua"):
                print(f"{c:14}{100 * np.mean([x[1] for x in out if x[0] == c]):6.2f}%")
            print(f"largest difference from the record {max(x[2] for x in out):.1e} m")
        else:
            out = list(pool.map(session, [r for r in SESSIONS if r["layout"] in keep]))
            for c in ("pursuit", "rolling_mpc", "streamingrua"):
                last = np.mean([x[3] for x in out if x[1] == c and x[2] != "none"])
                print(f"{c:14}last reversible moment {last:.2f} s")
            print(f"largest difference from the live end position {max(x[5] for x in out):.1e} m")
