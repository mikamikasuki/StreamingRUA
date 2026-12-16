"""Recompute paired effects, whole-layout intervals and timing bounds."""

from collections import Counter, defaultdict
from math import ceil
from statistics import mean, median

import numpy as np
from closure import check_embargo, rows

from srua.windows import handoff_bounds, observed_runs


def check(condition, label):
    if not condition:
        raise ValueError(label)


def ci(label, values, draws):
    y = np.asarray(values, dtype=float)
    sample = y[draws].mean(axis=1)
    lo, hi = np.percentile(sample, [2.5, 97.5])
    print(f"  {label:23} {100 * y.mean():6.2f} pp  [{100 * lo:6.2f}, {100 * hi:6.2f}]")
    return float(y.mean()), float(lo), float(hi)


def updates():
    calls = {int(r["n"]): r for r in rows("updates")}
    grades = {(int(r["n"]), r["mode"], int(r["target"])): int(r["ok"]) for r in rows("outcomes")}
    check(len(calls) == 512 and len(grades) == 12288, "Update panel size")
    ids = np.array(
        [
            sorted({int(r["idx"]) for r in calls.values() if int(r["template"]) == t})
            for t in range(8)
        ]
    )
    check(ids.shape == (8, 4) and len(set(ids.ravel())) == 32, "Template blocks")
    draws = ids[
        np.arange(8)[None, :, None], np.random.default_rng(689411).integers(4, size=(20000, 8, 4))
    ].reshape(-1, 32)
    check_embargo()
    primary = {
        (int(r["idx"]), int(r["a"]), int(r["b"])): n
        for n, r in calls.items()
        if r["arm"] == "revise" and r["k"] == "64"
    }
    check(len(primary) == 128, "Revise 64 balance")

    def scores(mode, change):
        return np.array(
            [
                mean(grades[primary[i, a, change], mode, z] for a in range(2) for z in range(4))
                for i in range(32)
            ]
        )

    print("Revise, k = 64   32 layouts   paired 95% intervals")
    differences = [scores("brake", b) - scores("run", b) for b in (0, 1)]
    d = ci("Brake - Run, reversal", differences[1], draws)
    ci("Brake - Run, confirm", differences[0], draws)
    interaction = ci("Interaction", differences[1] - differences[0], draws)
    gate = ci("Gate - 3/8", (scores("gate", 1) + scores("gate", 0)) / 2 - 0.375, draws)
    check(
        d == (0.40234375, 0.37109375, 0.43359375)
        and interaction[0] == 0.49609375
        and gate[0] == 0.08203125,
        "Registered paired contrasts",
    )

    # A single scanner chosen at 160 ms. A missing final defaults to the incumbent.
    hit, locked, ignore, grammar = [], [], [], []
    for n in primary.values():
        r = calls[n]
        a, j = int(r["a"]), int(r["j"])
        side = j ^ (1 - int(r["correct"])) if 80 <= int(r["final_tick"]) <= 160 else a
        hit.append(side == j)
        grammar.append(float(r[f"side{j}"]))
        locked.append(float(r[f"side{side}"]))
        ignore.append(float(r[f"side{a}"]))
    print(f"  Perfect closed grammar, fixed 160 ms   {mean(grammar):.2%}")
    predicted, measured = (1 + mean(hit)) / 4 - 0.375, mean(locked) - mean(ignore)
    print(f"  Locked gate gain   ideal {predicted:.2%}   replay {measured:.2%}")
    check((predicted, measured) == (0.119140625, 0.1171875), "Locked comparison")

    valid = [r for r in calls.values() if r["delay_ms"]]
    latency = sorted(float(r["delay_ms"]) for r in valid)
    check(len(latency) == 511 and sum(int(r["correct"]) for r in valid) == 480, "Service totals")
    print(
        f"Timely by gate   first k={latency[0] / 80:.1f}   half k={median(latency) / 80:.1f}"
        f"   90% k={latency[ceil(0.9 * len(latency)) - 1] / 80:.1f}"
    )
    for k in (32, 64):
        subset = [r for r in valid if int(r["k"]) == k]
        ontime = sum(0 <= int(r["final_tick"]) <= 160 for r in subset)
        print(
            f"  k={k}   measured {ontime}/{len(subset)}   pooled budget "
            f"{sum(t <= 80 * k for t in latency)}/{len(latency)}"
        )
    rev = [r for r in valid if int(r["b"])]
    for mode, opening, cut in [("Now", 80, "run"), ("Run", 160, "run"), ("Brake", 160, "brake")]:
        before = [
            r
            for r in rev
            if max(opening, 80 + ceil(float(r["delay_ms"]) / 100)) < int(r["cut_" + cut])
        ]
        print(
            f"  Delay / 100   {mode} before exclusion {len(before)}/{len(rev)}"
            f"   also correct {sum(int(r['correct']) for r in before)}"
        )


def service():
    feedback = {(r["i"], r["s"], r["k"]): r["passed"] == "True" for r in rows("feedback")}
    measured = rows("live")
    print("Gemini Live   384 shared calls   handoff gain bounds in insertions out of 64")
    for k in [1, 2, 4, 8, 16, 32]:
        group = [r for r in measured if int(r["k"]) == k]
        direct = [bool(int(r["now_ok"])) for r in group]
        alt = [feedback[r["i"], r["s"], r["k"]] for r in group]
        breach = [
            bool(r["now_breach"]) and float(r["now_breach"]) <= float(r["now_apply_sim"])
            for r in group
        ]
        lo, hi = handoff_bounds(direct, alt, breach)
        print(
            f"  k={k:2}   direct {sum(direct):2}   replay {sum(alt):2}   gain [{64 * lo:.0f}, {64 * hi:.0f}]"
        )
        check(len(group) == 64 and all(r["answer"] == r["truth"] for r in group), "Live balance")
        if k == 1:
            check(sum(breach) == 63, "Real-time breaches")
        if k == 2:
            check(sum(alt) == 56 and not any(breach), "Half-speed replay")


def transfers():
    g = defaultdict(dict)
    for r in rows("transfer"):
        if r["opening"] == "run":
            g[r["idx"], r["a"]][int(r["t"])] = bool(int(r["both"]))
    # Extra points near the exclusion are not part of the uniform grid.
    spans = [
        observed_runs({t: table[t] for t in range(80, 161, 2)}, step=2) for table in g.values()
    ]
    print(
        f"Observed dual catches   {len(g)} starts   multiple runs {sum(len(s) > 1 for s in spans)}"
    )


def switches():
    panel = rows("switch")
    check(
        len(panel) == 30720
        and min(min(float(r["cross"]), float(r["pair"])) for r in rows("margins")) > 1e-6,
        "Geometric checks",
    )
    draws = np.random.default_rng(91580431).integers(320, size=(20000, 320))
    for m in [1, 2, 4]:
        y = np.full((320, 2, 2, 4, 2), np.nan)
        gap = np.full((320, 2, 2), np.inf)
        events = Counter()
        for r in panel:
            if int(r["m"]) != m:
                continue
            i, a, t, z, off = (int(r[k]) for k in ("i", "a", "release", "target", "off"))
            b = (t - 80) // 10
            y[i, a, b, z, off] = int(r["ok"])
            if int(r["active"]) and not off:
                d = float(r["gap_mm"])
                gap[i, a, b] = min(gap[i, a, b], d)
                events[int(r["hit"]), int(d <= 0)] += 1
        check(np.isfinite(y).all() and np.isfinite(gap).all(), "Switch balance")
        intact, disabled = [y[..., j].mean(axis=(1, 3)) for j in range(2)]
        d, control = [v[:, 1] - v[:, 0] for v in (intact, disabled)]
        wait = (gap[:, :, 0] <= 0) & (gap[:, :, 1] > gap[:, :, 0])
        selected = np.where(wait[:, :, None], y[:, :, 1, :, 0], y[:, :, 0, :, 0]).mean(axis=(1, 2))
        print(
            f"Switch at 90 vs 80 ms   step {1 / m} ms   {intact[:, 0].mean():.2%} to "
            f"{intact[:, 1].mean():.2%}   contacts {events[1, 1]}/2560 correctly predicted"
        )
        check(events[1, 1] + events[0, 0] == 2560, "Contact classification")
        ci("Intact", d, draws)
        ci("Contact off", control, draws)
        interaction = ci("Interaction", d - control, draws)
        ci("Rule - fixed 90", selected - intact[:, 1], draws)
        if m == 1:
            check(interaction[0] == 278 / 2560 and sum(wait.ravel()) == 316, "Primary switch")


if __name__ == "__main__":
    updates()
    service()
    verified = defaultdict(set)
    for r in rows("triplets"):
        if int(r["cert"]):
            verified[r["us"]].add(r["i"])
    print("Three parcels   certified pairs per grid", {k: len(v) for k, v in verified.items()})
    check(len(set.intersection(*verified.values())) == 244, "Triplet intersection")
    transfers()
    switches()
