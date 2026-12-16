"""Read the paired data and draw the repository overview."""

from pathlib import Path
from statistics import mean

import numpy as np
from closure import rows, verify
from colors import GOLD, LIGHT, NAVY, RED, plt, save

OUT = Path(__file__).resolve().parents[1] / "results"


def overview():
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.2))
    fig.subplots_adjust(left=0.06, right=0.975, bottom=0.22, top=0.77, wspace=0.33)
    for ax, title in zip(
        axes, ["A    Delay budget", "B    Motion before the answer", "C    Timing of the switch"]
    ):
        ax.set_title(title, size=12, pad=12, weight="normal")
        ax.tick_params(labelsize=9)
        ax.grid(axis="y", color=LIGHT, lw=0.4)
        ax.set_axisbelow(True)
    a, b, c = axes
    trials = rows("updates")
    valid = [r for r in trials if r["delay_ms"]]
    k = np.sort([float(r["delay_ms"]) / 80 for r in valid])
    a.step([0, *k], np.arange(len(k) + 1) / len(k) * 100, where="post", lw=1.7)
    a.set(xlim=(0, 80), ylim=(0, 103), xticks=[1, 16, 32, 48, 64, 80], yticks=[0, 25, 50, 75, 100])
    a.plot([k[0], np.median(k)], [0, 50], "o", color=RED, ms=4)
    a.text(22, 6, "First at 24.4", ha="right", size=9)
    a.text(42, 47, "Half at 37.9", size=9)
    a.set_xlabel("Clock ratio k", size=10)
    a.set_ylabel("Final available by 160 ms (%)", size=9)
    for rate in [32, 64]:
        r = [t for t in valid if int(t["k"]) == rate]
        a.scatter(
            rate,
            mean(0 <= int(t["final_tick"]) <= 160 for t in r) * 100,
            marker="s",
            s=25,
            facecolor="white",
            edgecolor=GOLD,
            zorder=5,
        )
    a.text(0.05, 0.88, "511 final answers", transform=a.transAxes, fontsize=9)
    for i, (key, values) in enumerate(verify().items()):
        time, freq = np.unique(values, return_counts=True)
        d = 0.36 * freq / max(freq)
        color = NAVY if key != "scan" else GOLD
        b.vlines(time, i - d, i + d, color=color, lw=1.5)
        b.text(max(values) + 5, i, f"{np.median(values):g}", fontsize=9, va="center", color=color)
    b.set(ylim=(4.6, -0.6), xlim=(20, 206), xticks=[40, 80, 120, 160, 200])
    b.set_yticks(range(5), ["Run", "Brake", "Gate", "Model", "Scan"])
    b.set_xlabel("Time to first exclusion (ms)", size=10)
    b.grid(False)
    b.axvline(80, color=RED, ls=":", lw=1)
    b.text(110, 0, "512 starts", size=9, va="center")
    table = rows("switch")
    for label, off, color in [("Intact", "0", NAVY), ("Contact off", "1", GOLD)]:
        m = np.zeros((320, 2))
        for r in table:
            if r["m"] == "1" and r["off"] == off:
                m[int(r["i"]), int(r["release"] == "90")] += int(r["ok"]) / 8
        draws = np.random.default_rng(91580431).integers(320, size=(20000, 320))
        lo, hi = np.percentile(m[draws].mean(axis=1) * 100, [2.5, 97.5], axis=0)
        y = m.mean(axis=0) * 100
        c.errorbar(
            [0, 1],
            y,
            [y - lo, hi - y],
            color=color,
            capsize=3,
            marker="o",
            lw=1.6,
            ms=4,
            ls="-" if off == "0" else "--",
        )
        c.text(-0.06, y[0], f"{y[0]:.1f}", ha="right", va="center", color=color, size=9)
        c.text(1.06, y[1], f"{y[1]:.1f}", va="center", color=color, size=9)
        c.text(
            0.44 if off == "1" else 0.70,
            y.mean() + (0.8 if off == "1" else -2.2),
            label,
            ha="center",
            color=color,
            size=9,
        )
    c.set(xlim=(-0.3, 1.3), ylim=(32, 52), yticks=[35, 40, 45, 50])
    c.set_xticks([0, 1], ["80 ms", "90 ms"])
    c.set_ylabel("Completion (%)", size=10)
    c.set_xlabel("Transfer after the same reversal", size=10)
    c.text(0.96, 0.05, "320 new layouts", transform=c.transAxes, ha="right", size=9)
    save(fig, OUT / "overview")


if __name__ == "__main__":
    overview()
