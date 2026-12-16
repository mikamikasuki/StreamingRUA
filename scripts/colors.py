"""Shared print-size palette. Import before creating axes."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
NAVY = INK = "#2B3F5C"
GOLD = "#A88A55"
SAND = "#C8B890"
GRAY = "#8C8C8C"
LIGHT = "#D9D9D9"
RED = "#B05048"
PARCHMENT = "#F0E0C8"
DEEP = "#E0D0B0"
WHITE = "#FFFFFF"
DIVERGING = LinearSegmentedColormap.from_list("balance", [NAVY, WHITE, GOLD], N=257)
SEQUENTIAL = mpl.colormaps["cividis"]


def style():
    plt.style.use(str(HERE / "paper.mplstyle"))
    mpl.rcParams.update(
        {
            "axes.prop_cycle": mpl.cycler(color=[NAVY, GOLD, GRAY, SAND, RED]),
            "axes.edgecolor": GRAY,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": LIGHT,
        }
    )


def save(fig, path):
    p = Path(path)
    fig.savefig(p.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(p.with_suffix(".png"), dpi=240)


style()
