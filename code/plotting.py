"""
plotting.py defines one visual style for every figure of the project.

Colours: slots 1-3 of a colour-vision-deficiency-checked categorical palette
(blue = defensive, orange = cyclical, aqua = reference series); grey for
de-emphasised or excluded data. Every figure is saved twice in figures/:
PDF for the paper, PNG for the video.

Code written with the assistance of Claude (Anthropic, Claude Opus 5.5);
typed, reviewed and annotated by the author.
"""
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import config

# ---------------------------------------------------------------------------
# 1. Palette and style
# ---------------------------------------------------------------------------
COLORS = {
    "defensive": "#257de0",   # blue
    "cyclical": "#f47230",    # orange
    "reference": "#00b894",   # aqua: official / benchmark series
}
MUTED = "#9c9c9c"   # de-emphasised series (excluded or comparison data)
INK = "#191919"     # titles and main text
INK_2 = "#666666"   # axis labels, ticks, notes
GRID = "#e7e7e7"    # gridlines
AXIS = "#c2c2c2"    # axis lines
SHADE = "#efefef"   # shaded periods (regimes, crises)


def set_style():
    """Apply the project style to every figure drawn afterwards."""
    mpl.rcParams.update({
        "figure.figsize": (7, 3.4),
        "figure.dpi": 110,
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def save_figure(fig, name):
    """Save a figure as figures/<name>.pdf (paper) and figures/<name>.png (video)."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(config.FIGURES / f"{name}.{ext}", dpi=200)
    print(f"Saved figures/{name}.pdf and figures/{name}.png")


def _marker(color):
    """Marker style shared by line charts: filled dot with a white ring."""
    return dict(color=color, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.2)


# ---------------------------------------------------------------------------
# 2. Data-audit figures
# ---------------------------------------------------------------------------
def plot_fx_date_shift(ecb, yahoo, start, end, event):
    """EUR/CHF from the ECB and from Yahoo around a dated event."""
    ecb, yahoo = ecb.loc[start:end].dropna(), yahoo.loc[start:end].dropna()
    event = pd.Timestamp(event)

    fig, ax = plt.subplots()
    ax.plot(yahoo, label="Yahoo Finance (EURCHF=X)", **_marker(MUTED))
    ax.plot(ecb, label="ECB reference rate (fixed ~14:10 CET)", **_marker(COLORS["reference"]))
    ax.axvline(event, color=INK_2, linestyle=(0, (6, 4)), linewidth=1.2, zorder=0)
    ax.annotate("SNB abandons the floor\n" + event.strftime("%d %b %Y") + ", 10:30 CET",
                xy=(event, ax.get_ylim()[1]), xytext=(6, -4), textcoords="offset points",
                va="top", fontsize=8, color=INK_2)

    ax.set_ylabel("CHF per EUR")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("The ECB rate shows the shock on the right day, Yahoo one day late")
    return fig