"""One colour and marker per sampler family for all paper figures.

Colours: the first six slots of a categorical palette checked for colour-vision-deficiency separation
(adjacent-pair Delta E >= 8 in OKLab x 100). Some slots are below 3:1 contrast on white, so every series also
has its own marker and the figures carry legends; the numbers behind each figure are written to CSV.
"""

from __future__ import annotations

FAMILIES = ["LUCJ", "PITE", "SKQD", "ITE-ideal", "Ground", "PITE-centre"]
COLOR = {"LUCJ": "#257de0", "PITE": "#f47230", "SKQD": "#00b894", "ITE-ideal": "#f2a600", "Ground": "#ee7fac",
         "PITE-centre": "#008a17", "PITE-trotter": "#6a4ce2"}
MARKER = {"LUCJ": "o", "PITE": "s", "SKQD": "^", "ITE-ideal": "D", "Ground": "v", "PITE-centre": "P", "PITE-trotter": "X"}
TEXT = "#333333"
GRID = "#e6e6e6"


def apply(plt) -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "lines.linewidth": 1.5, "lines.markersize": 4, "axes.edgecolor": "#888888",
        "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "legend.frameon": False,
    })
