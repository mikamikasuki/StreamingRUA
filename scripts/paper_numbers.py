"""Recompute the numbers of arXiv:2612.37232 from the released records and compare.

python scripts/paper_numbers.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/streaming"
ARMS = ("fetch", "meta", "panda", "ur5e", "iiwa", "kinova3", "jaco")
failed = []


def table(name, folder=DATA):
    with open(folder / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def show(label, value, paper, digits=1):
    ok = abs(float(value) - paper) <= .5 * 10.0**-digits + 1e-9
    if not ok:
        failed.append(label)
    print(f"  {'ok ' if ok else 'NO '} {label:<66}{value:>10.{digits}f}{paper:>10.{digits}f}")


def section(title):
    print(f"\n{title:<72}{'records':>9}{'paper':>10}")


def insertion():
    section("Insertion with Gemini Live, completions of 64 (Table 1)")
    rows = table("live", ROOT / "data")
    for k, n in zip((1, 2, 4, 8, 16, 32), (0, 0, 5, 57, 64, 64)):
        show(f"clock ratio {k}, reply used at once", sum(int(r["now_ok"]) for r in rows if int(r["k"]) == k), n, 0)
    show("correct replies of 384", sum(r["truth"] == r["answer"] for r in rows), 384, 0)
    feedback = table("feedback", ROOT / "data")
    show("clock ratio 2, backing off while shifting", sum(r["passed"] == "True" for r in feedback if r["k"] == "2"), 56, 0)


def boundary():
    section("One motion serves two requests, percent (Figure 2)")
    load = np.round(np.arange(.55, 1.46, .1), 2)
    below, above = [], []
    for arm in ARMS:
        f = np.load(DATA / f"boundary_{arm}.npz")
        ok = (f["err"] <= .55).all(-1)
        both, alone = ok[:, :, :, 0], ok[:, :, :, 1]
        for store, side in ((below, load < 1), (above, load > 1)):
            store.append(100 * (both & alone)[..., side].sum() / alone[..., side].sum())
    show("seven arms, below the predicted boundary", np.mean(below), 92.5)
    show("seven arms, above it", np.mean(above), 2.4)
    f = np.load(DATA / "boundary_actuator.npz")
    ok = (f["err"] <= .08).all(-1)
    both, alone = ok[:, :, 0], ok[:, :, 1]
    distance = np.abs(f["n"])[:, None, None] * f["sep"][..., None]
    measured = ((distance - .16) / f["cap"][:, :, None]).max(-1)
    show("hidden lag and backlash, below the measured boundary", 100 * both[(measured < 1) & alone].mean(), 96.9)
    show("hidden lag and backlash, above it", 100 * both[(measured >= 1) & alone].mean(), 3.1)


def margins():
    section("The margin when the report arrives (Figure 3)")
    for arm, n in (("panda", 98.9), ("fetch", 99.97)):
        rows = table(f"margins_{arm}")
        sign = (column(rows, "margin_steps") >= 0) == (column(rows, "completed") > 0)
        show(f"{arm}, outcomes classified by its sign, percent", 100 * sign.mean(), n, 1 if arm == "panda" else 2)
        show(f"{arm}, outcomes", len(rows), 14195, 0)
    for arm, ours, mpc in (("panda", 93.92, 91.18), ("fetch", 97.93, 97.90)):
        rows = table(f"fixture_{arm}")
        show(f"{arm}, StreamingRUA, percent", 100 * column(rows, "streamingrua").mean(), ours, 2)
        show(f"{arm}, rolling MPC with the same optimum, percent", 100 * column(rows, "rolling_mpc").mean(), mpc, 2)
    for arm, gain in (("panda", 2.68), ("fetch", 1.74)):
        rows = table(f"margin_rule_{arm}")
        delta = column(rows, "rolling_mpc_with_rule_jump") - column(rows, "rolling_mpc_jump")
        show(f"{arm}, largest-margin rule added to MPC, points", 100 * delta.mean(), gain, 2)
    rows = table("metaworld_reach")
    show("Meta-World reach-v3, StreamingRUA, percent", 100 * column(rows, "streamingrua").mean(), 76.35, 2)
    show("Meta-World reach-v3, rolling MPC, percent", 100 * column(rows, "rolling_mpc").mean(), 68.56, 2)


def messages():
    section("One message goes missing, 1,024 Fetch layouts, percent")
    rows = [r for r in table("messages") if r["messages"] == "first_missing"]
    for key, n in (("streamingrua", 89.93), ("mean_pursuit", 82.61), ("mpc", 81.08)):
        show(key, 100 * column(rows, key).mean(), n, 2)


def reserve():
    section("What a reserve buys on 256 moving Panda fixtures, percent")
    rows = table("reserve_panda")
    for e, broken, kept in ((0, 3.28, 96.49), (.17, .28, 99.69)):
        r = [x for x in rows if float(x["reserve"]) == e]
        show(f"reserve {e:.2f}, broken promises", 100 * column(r, "broken").mean(), broken, 2)
        show(f"reserve {e:.2f}, promises kept", 100 * column(r, "kept").mean() / column(r, "promised_mass").mean(), kept, 2)


def forecast():
    section("When staying uncommitted pays, 1,024 layouts (Figure 4)")
    f = np.load(DATA / "forecast_outcomes.npz")
    hit = 100 * f["completed"].mean(0)
    names = list(f["controllers"])
    ours, mean, mpc = (hit[:, names.index(k)] for k in ("streamingrua", "mean_pursuit", "rolling_mpc"))
    predicted = column(table("forecast_prediction"), "gain")
    show("delay of the largest gain, forecast", predicted.argmax(), 15, 0)
    show("delay of the largest gain, measured", (ours - mean).argmax(), 14, 0)
    show("first delay with a gain above five points, forecast", np.flatnonzero(predicted > .05)[0], 8, 0)
    show("first delay with a gain above five points, measured", np.flatnonzero(ours - mean > 5)[0], 8, 0)
    show("delay 8, lead over rolling MPC, points", ours[8] - mpc[8], 31.3)
    for key, n in (("mean_pursuit", 20.2), ("rolling_mpc", 44.7), ("streamingrua", 57.8), ("streamingrua_reserve", 62.8)):
        show(f"delay 12, {key}, percent", hit[12, names.index(key)], n)


def camera():
    section("Camera and Qwen2.5-0.5B in the loop, completions of 512")
    rows = table("camera_qwen05")
    for c, total, revised in (("streamingrua", 318, 197), ("pursuit", 126, 2)):
        r = [x for x in rows if x["controller"] == c]
        show(c, column(r, "completed").sum(), total, 0)
        show(f"{c}, on 384 revisions", sum(int(x["completed"]) for x in r if x["revised"] == "1"), revised, 0)


def push():
    section("FetchPush, a correction at tick 42 of 50, percent")
    f = np.load(DATA / "push_42.npz")
    prior = np.array([.7, .3])
    index = np.arange(512)
    show("motion chosen by geometry", 100 * (f["outcomes"][index, 1, f["chosen"]] @ prior).mean(), 83.34, 2)
    show("motion chosen by time alone", 100 * (f["outcomes"][:, 1, int(f["timer"])] @ prior).mean(), 74.41, 2)


def catching():
    section("Catching, 320 layouts and 2,560 outcomes (Figure 5)")
    rows = [r for r in table("switch", ROOT / "data") if r["m"] == "1" and r["active"] != ""]
    count = defaultdict(lambda: defaultdict(int))
    for r in rows:
        count[r["off"], r["release"]][r["i"], r["a"], r["target"]] = int(r["ok"])
    total = {k: sum(v.values()) for k, v in count.items()}
    show("turn at 80 ms", total["0", "80"], 911, 0)
    show("turn at 90 ms", total["0", "90"], 1227, 0)
    show("gain of the later turn, points", 100 * (total["0", "90"] - total["0", "80"]) / 2560, 12.34, 2)
    show("the same without bracket contact", 100 * (total["1", "90"] - total["1", "80"]) / 2560, 1.48, 2)


def duplex():
    section("Gemini Live Duplex 1 in the loop, 112 revised layouts (Table 14)")
    rows = [r for r in table("duplex_sessions") if r["kind"] != "none"]
    last = {c: column([r for r in rows if r["controller"] == c], "last_reversible") for c in ("pursuit", "rolling_mpc", "streamingrua")}
    for c, n in (("pursuit", 4.34), ("rolling_mpc", 5.15), ("streamingrua", 5.12)):
        show(f"last reversible moment, {c}, s", last[c].mean(), n, 2)
    show("final request kept reachable longer than pursuit, s", (last["streamingrua"] - last["pursuit"]).mean(), .78, 2)
    forecast = [r for r in table("duplex_prediction") if r["kind"] != "none"]
    show("the same, predicted before any session, s", column(forecast, "predicted_gain_s").mean(), .84, 2)
    for c, n, done in (("pursuit", 1.8, 1), ("rolling_mpc", 61.9, 3), ("streamingrua", 7.5, 1)):
        r = [x for x in rows if x["controller"] == c]
        show(f"median planning per episode, {c}, ms", np.median(column(r, "planning_ms")), n)
        show(f"completed live of 112, {c}", column(r, "completed").sum(), done, 0)
    replays = [r for r in table("duplex_replays") if r["kind"] != "none"]
    for c, sooner, word in (("pursuit", 5.7, 37.5), ("rolling_mpc", 9.8, 58.0), ("streamingrua", 11.6, 62.5)):
        r = [x for x in replays if x["controller"] == c]
        show(f"commands 500 ms sooner, {c}, percent", 100 * column([x for x in r if x["schedule"].endswith("sooner")], "completed").mean(), sooner)
        show(f"command at word end, {c}, percent", 100 * column([x for x in r if x["schedule"] == "word_end"], "completed").mean(), word)


if __name__ == "__main__":
    for part in (insertion, boundary, margins, messages, reserve, forecast, camera, push, catching, duplex):
        part()
    if failed:
        raise SystemExit(f"\n{len(failed)} numbers differ: {failed}")
    print("\nEvery number matches the paper.")
