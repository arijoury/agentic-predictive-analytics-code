"""Figure defaults that survive black-and-white print (O'Reilly animal books).

Max printable figure size is 4.8 x 7 inches; text must stay >= 8 pt.
We distinguish series by line style, marker, and hatch, not by color.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRAYS = ["#000000", "#555555", "#8c8c8c", "#bdbdbd"]
LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D"]
HATCHES = ["", "///", "...", "xxx"]
WIDTH = 4.8

OUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "figures"


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=GRAYS) + plt.cycler(linestyle=LINESTYLES),
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.dpi": 100,
    })


def save(fig, chapter: str, name: str) -> Path:
    path = OUT_DIR / chapter / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path.relative_to(OUT_DIR.parents[1])}")
    return path


setup()
