"""Native-size 0.49-column rendering. Every occupied simulated millisecond is retained."""

import csv
from pathlib import Path

import numpy as np
from closure import rows, verify
from colors import GOLD, GRAY, NAVY, RED, plt, save
from matplotlib.patches import Rectangle

BLACK = "black"
D = Path(__file__).resolve().parents[1] / "results"


def build():
    D.mkdir(exist_ok=True)
    windows = verify()
    lag = [float(r["delay_ms"]) for r in rows("updates") if r["delay_ms"]]
    assert len(lag) == 511
    L = np.median(lag)
    width = 122.4
    height = 115.0
    fig = plt.figure(figsize=(width / 72, height / 72))
    p = fig.add_axes([0, 0, 1, 1])
    p.set(xlim=(0, width), ylim=(0, height))
    p.axis("off")

    def ink(x, y, s, color=BLACK, ha="center", sz=7.35, **kw):
        p.text(x, y, s, ha=ha, va="center", fontsize=sz, color=color, **kw)

    # Linear time until 221 ms. Two explicit axis gaps cover empty regions.
    def x(t):
        if t <= 221:
            return 23.6 + (t - 22) * 0.330
        if 294 <= t <= 313:
            return 98.6 + (t - 294) * 0.330
        if 3019 <= t <= 3045:
            return 111.1 + (t - 3019) * 0.330
        raise ValueError(t)

    y0 = 17.5
    yt = 91.6
    ref = [
        (L / 100, "100×", "30.3"),
        (213, "Visual", "213"),
        (L / 10, "10×", "303"),
        (L, "1×", "3031"),
    ]
    for i, (t, name, n) in enumerate(ref):
        xv = x(t)
        c = GRAY if i == 1 else RED
        p.plot([xv, xv], [y0, yt], color=c, lw=0.60, ls=(0, (2, 1.7)) if i == 1 else "-", zorder=1)
        tx = [xv, 79.9, 97.6, 114.6][i]
        ink(tx, 108, name, c, sz=7.3)
        ink(tx, 99.6, n, c, sz=7.25)
        if i in [1, 2]:
            p.plot([tx, xv], [95.6, yt], c=c, lw=0.42)
    for left, right in [(22, 221), (294, 313), (3019, 3045)]:
        p.plot([x(left), x(right)], [y0, y0], color=GRAY, lw=0.50)
    for xc in (94.88, 107.95):
        for xx in [xc - 0.70, xc + 0.70]:
            p.plot([xx - 0.6, xx + 0.6], [y0 - 1.58, y0 + 1.58], color=GRAY, lw=0.59)
    for tick in [30, 80, 120, 170]:
        xx = x(tick)
        p.plot([xx, xx], [y0, y0 - 1.7], color=GRAY, lw=0.48)
        ink(xx, 11, str(tick), NAVY, sz=7.25)
    ink(115, 10.8, "ms", NAVY)
    ink(1, 3.45, "512 starts", ha="left", sz=7.25)
    ink(121, 3.45, "511 replies", ha="right", sz=7.25)
    reg = []
    for idx, (mode, key, color, name) in enumerate(
        [
            ("run", "opp_remaining", NAVY, "Run"),
            ("brake", "opp_remaining", NAVY, "Brake"),
            ("gate", "opp_remaining", NAVY, "Gate"),
            ("model", "opp_remaining", NAVY, "Model"),
            ("run", "member_remaining", GOLD, "Scan"),
            ("run", "timer", GRAY, "Timer"),
        ]
    ):
        y = 85.6 - 12.16 * idx
        ink(21, y, name, NAVY, ha="right")
        series = np.array([80] * 512 if key == "timer" else windows[name.lower()])
        u, counts = np.unique(series, return_counts=True)
        assert sum(counts) == 512 and np.max(u) <= 170
        if key == "timer":
            p.plot(x(80), y, marker="s", ms=3.3, color=color)
        else:
            for t, c in zip(u, counts):
                xx = x(t)
                h = 5.34 * c / max(counts)
                p.add_patch(
                    Rectangle(
                        (xx - 0.155, y - h), 0.31, 2 * h, facecolor=color, edgecolor="none", lw=0
                    )
                )
            # Bridge within the raw range only, denoting support extrema.
            if idx != 3:
                p.plot([x(min(u)), x(max(u))], [y, y], color=color, lw=0.36, alpha=0.67, zorder=0.5)
        ink(
            [x(49), x(98), x(103), x(174), x(74), x(90)][idx],
            y,
            "%g" % np.median(series),
            color,
            ha="right" if idx in [1, 2] else "left",
        )
        for t, c in zip(u, counts):
            reg.append(
                dict(row=name, time_ms=t, n=c, total=len(series), median_ms=np.median(series))
            )
    with (D / "frequencies.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(reg[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(reg)
    save(fig, D / "windows_broken")


if __name__ == "__main__":
    build()
