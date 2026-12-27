"""
plotting.py defines one visual style for every figure of the project.

Colours: slots 1-3 of a colour-vision-deficiency-checked categorical palette
(blue = defensive, orange = cyclical, aqua = reference series); grey for
de-emphasised or excluded data. Every figure is saved twice in figures/:
PDF for the paper, PNG for the video.

Code written with the assistance of Claude (Anthropic, Claude Opus 5.5); Review and additional annotations by the author.
"""
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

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
NEGATIVE = "#ec4647"  # red pole of the diverging scale (correlations)

# Readable names of the model inputs (config.FEATURES)
FEATURE_LABELS = {
    "eurchf_ret": "EUR/CHF return",
    "eurchf_ret_4w": "EUR/CHF return, 4-week avg",
    "vix_level": "VIX level",
    "vix_change": "VIX change",
    "vix_change_4w": "VIX change, 4-week avg",
    "snb_change_13w": "SNB rate change, 13 weeks",
    "vix_high": "VIX above 25",
    "eurchf_floor": "EUR/CHF floor in force",
}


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
    return dict(color=color, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.2)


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
    ax.annotate("SNB abandons the floor\n" + event.strftime("%d %b %Y") + ", 10:30 CET", xy=(event, ax.get_ylim()[1]), xytext=(6, -4), textcoords="offset points", va="top", fontsize=8, color=INK_2)

    ax.set_ylabel("CHF per EUR")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("The ECB rate shows the shock on the right day, Yahoo one day late")
    return fig


def _rebased(series, start, end):
    """Series between two dates, rebased to 100 on the first day."""
    s = series.loc[start:end].dropna()
    return 100 * s / s.iloc[0]


def plot_spinoffs(holcim, sika, amrize_date, novartis, sandoz_date, days=30):
    """Two spin-offs: not adjusted by Yahoo (Holcim) vs adjusted (Novartis)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
    for ax, date, series, title in [
        (left, amrize_date, {"Holcim (excluded)": (holcim, MUTED), "Sika (kept)": (sika, COLORS["cyclical"])}, "Amrize spin-off: not adjusted"),
        (right, sandoz_date, {"Novartis": (novartis, COLORS["defensive"])}, "Sandoz spin-off: adjusted"),
    ]:
        date = pd.Timestamp(date)
        start, end = date - pd.Timedelta(days=days), date + pd.Timedelta(days=days)
        for label, (s, color) in series.items():
            ax.plot(_rebased(s, start, end), color=color, label=label)
        ax.axvline(date, color=INK_2, linestyle=(0, (6, 4)), linewidth=1.2, zorder=0)
        ax.set_title(title + " (" + date.strftime("%d %b %Y") + ")", fontsize=9)
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.legend(loc="lower left")
    left.set_ylabel("Adjusted price (first day = 100)")
    fig.suptitle("Yahoo adjusts some spin-offs but not others: each stock must be checked", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def plot_betas(table, defensive, cyclical, title="Weekly betas: three estimates per stock"):
    """Dot plot: one row per stock, one marker per beta estimate."""
    markers = {"Pre-sample (2005-2009), vs SMI": "o", "Sample (2010-2026), vs SMI": "s", "Sample (2010-2026), vs equal-weighted": "D"}
    order = table.mean(axis=1).sort_values().index
    color = {t: COLORS["defensive"] if t in defensive else COLORS["cyclical"] if t in cyclical else MUTED for t in order}

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axvline(1, color=INK_2, linestyle=(0, (6, 4)), linewidth=1.2, zorder=0)
    for y, ticker in enumerate(order):
        row = table.loc[ticker].dropna()
        ax.plot([row.min(), row.max()], [y, y], color=GRID, linewidth=3, zorder=1)
        for col, value in row.items():
            offset = (list(markers).index(col) - 1) * 0.18     # small vertical shift: no hidden marker
            ax.plot(value, y + offset, marker=markers[col], linestyle="none", markersize=6, color=color[ticker], markeredgecolor="white", markeredgewidth=1, zorder=2)
    names = {**config.DEFENSIVE, **config.CYCLICAL, config.ROBUSTNESS_SWAP["in"]: "BKW (robustness only)"}
    ax.set_yticks(range(len(order)), [names.get(t, t) for t in order])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Weekly beta")
    handles = [plt.Line2D([], [], marker=m, linestyle="none", color=INK_2, label=k) for k, m in markers.items()]
    handles += [plt.Line2D([], [], marker="o", linestyle="none", color=COLORS[b], label=b.capitalize()) for b in ("defensive", "cyclical")]
    handles += [plt.Line2D([], [], marker="o", linestyle="none", color=MUTED, label="Robustness only")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.set_title(title)
    return fig


def plot_rolling_betas(rolling, defensive, cyclical, title="Rolling 2-year betas: basket mean and range of members"):
    """Average 2-year rolling beta of each basket, with the range of its members."""
    fig, ax = plt.subplots()
    ax.axhline(1, color=INK_2, linestyle=(0, (6, 4)), linewidth=1.2, zorder=0)
    for name, members in [("defensive", list(defensive)), ("cyclical", list(cyclical))]:
        b = rolling[members].dropna(how="all")
        ax.fill_between(b.index, b.min(axis=1), b.max(axis=1), color=COLORS[name], alpha=0.12, linewidth=0)
        ax.plot(b.mean(axis=1), color=COLORS[name], label=f"{name.capitalize()} basket (mean, range)")
    ax.set_ylabel("Rolling beta (104 weeks)")
    ax.legend(loc="upper left")
    ax.set_title(title)
    return fig


def plot_snb_vs_saron(snb_rate, saron, start, end, title="SNB rate used in the model and SARON, the market rate it steers"):
    """Spliced SNB rate (step line) against SARON, the market rate it steers."""
    fig, ax = plt.subplots()
    ax.plot(saron.loc[start:end].dropna(), color=COLORS["reference"], linewidth=1.2, label="SARON (market overnight rate)")
    ax.plot(snb_rate.loc[start:end], color=INK, drawstyle="steps-post", label="SNB rate used in the model (Libor range midpoint, then policy rate)")
    ax.axvline(pd.Timestamp(config.SNB_POLICY_RATE_START), color=INK_2, linestyle=(0, (6, 4)), linewidth=1.2, zorder=0)
    ax.annotate("SNB policy rate\nintroduced", xy=(pd.Timestamp(config.SNB_POLICY_RATE_START), ax.get_ylim()[1]), xytext=(6, -4), textcoords="offset points", va="top", fontsize=8, color=INK_2)
    ax.set_ylabel("Percent")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    ax.set_title(title)
    return fig

# ---------------------------------------------------------------------------
# 3. Exploration figures (04_explore)
# ---------------------------------------------------------------------------
def _runs(flag):
    """(first, last) Friday of each run of consecutive weeks where flag == 1."""
    flag = flag.astype(bool)
    run_id = (flag != flag.shift()).cumsum()
    return [(g.index[0], g.index[-1]) for _, g in flag[flag].groupby(run_id[flag])]


def _shade_weeks(ax, flag, label):
    """Grey band over each run of flagged weeks (a week runs Saturday to Friday)."""
    for i, (first, last) in enumerate(_runs(flag)):
        ax.axvspan(first - pd.Timedelta(days=6), last, color=SHADE, linewidth=0, zorder=0, label=label if i == 0 else None)


def _mark_holdout(ax, start):
    """Dashed vertical line where the hold-out period begins."""
    ax.axvline(start, color=INK_2, linestyle=(0, (6, 4)), linewidth=1.2, zorder=1)
    ax.annotate("Hold-out\nstarts", xy=(start, 1), xycoords=("data", "axes fraction"), xytext=(5, -2), textcoords="offset points", va="top", fontsize=8, color=INK_2)

def plot_cumulative(baskets, vix_high, holdout_start, title="Cumulative performance of the two baskets (weeks with VIX above 25 shaded)"):
    """Growth of 100 invested in each basket, from weekly log returns."""
    fig, ax = plt.subplots()
    _shade_weeks(ax, vix_high, "VIX above 25")
    for name in ("defensive", "cyclical"):
        growth = 100 * np.exp(baskets[name].cumsum())
        ax.plot(growth, color=COLORS[name], label=f"{name.capitalize()} basket")
    _mark_holdout(ax, holdout_start)
    ax.set_ylabel("Value of 100 invested (log returns, no costs)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title(title)
    return fig

def plot_predictors(eurchf, vix, snb, floor, title="The three predictors, weekly values used by the models"):
    """Small multiples: EUR/CHF, VIX and SNB rate on a shared time axis."""
    fig, axes = plt.subplots(3, 1, figsize=(7, 5.6), sharex=True)
    panels = [
        (eurchf, "EUR/CHF (ECB, Friday)", "CHF per EUR", None),
        (vix, f"VIX (Thursday close), dashed line = threshold {config.VIX_THRESHOLD:.0f}", "Index points", config.VIX_THRESHOLD), (snb, "SNB rate (Friday)", "Percent", 0.0),
    ]
    for ax, (series, name, unit, line) in zip(axes, panels):
        ax.plot(series, color=INK, linewidth=1.2, drawstyle="steps-post" if series is snb else "default")
        if line is not None:
            ax.axhline(line, color=INK_2, linestyle=(0, (6, 4)), linewidth=1, zorder=0)
        ax.set_title(name, fontsize=9)
        ax.set_ylabel(unit)
    start, end = (pd.Timestamp(d) for d in floor)
    axes[0].axvspan(start, end, color=SHADE, linewidth=0, zorder=0)
    axes[0].annotate("Floor at 1.20", xy=(start, 0), xycoords=("data", "axes fraction"), xytext=(4, 3), textcoords="offset points", va="bottom", fontsize=8, color=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return fig

def plot_rolling_share(spread, holdout_start, window=52, title="Share of weeks in which the defensive basket beats the cyclical one (rolling 52 weeks)"):
    """Rolling share of weeks with a positive spread, against 50% and the full-sample share."""
    share = (spread > 0).astype(float).rolling(window).mean().dropna()
    fig, ax = plt.subplots()
    ax.axhline(0.5, color=INK_2, linestyle=(0, (6, 4)), linewidth=1.2, zorder=0)
    ax.axhline((spread > 0).mean(), color=COLORS["reference"], linewidth=1.2, zorder=0, label=f"Full-sample share ({(spread > 0).mean():.1%})")
    ax.plot(share, color=COLORS["defensive"], label=f"Rolling {window}-week share")
    _mark_holdout(ax, holdout_start)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Weeks won by the defensive basket")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title(title)
    return fig

def plot_correlations(corr, title="Correlations between the model inputs (training weeks)"):
    """Lower-triangle heatmap without the diagonal, diverging red - grey - blue scale."""
    cmap = LinearSegmentedColormap.from_list("div", [NEGATIVE, SHADE, COLORS["defensive"]]).with_extremes(bad="white")
    sub = corr.iloc[1:, :-1]                               # drop the 1.00 diagonal
    values = sub.to_numpy().copy()
    values[np.triu_indices_from(values, k=1)] = np.nan      # keep each pair once
    rows = [FEATURE_LABELS.get(c, c) for c in sub.index]
    cols = [FEATURE_LABELS.get(c, c) for c in sub.columns]

    fig, ax = plt.subplots(figsize=(6.4, 5))
    image = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1)
    for i in range(len(rows)):
        for j in range(i + 1):
            v = values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.7)
    bar.outline.set_visible(False)
    bar.set_label("Correlation")
    ax.set_title(title)
    return fig


# ---------------------------------------------------------------------------
# 4. Model figures (05_models)
# ---------------------------------------------------------------------------
def plot_walk_forward_scheme(index, n_train, n_folds, weeks, title="Walk-forward tuning on the training weeks, then one final test on the hold-out"):
    """One row per fold. Training weeks, validation block. Last row: final fit and hold-out."""
    dates = mdates.date2num(index)
    width = lambda a, b: dates[b - 1] - dates[a] + 7        # span of weeks a..b-1, in days
    first_val = n_train - n_folds * weeks

    fig, ax = plt.subplots(figsize=(7, 3.6))
    rows = []
    for k in range(n_folds):
        start = first_val + k * weeks
        rows.append((f"Fold {k + 1}", [(0, start, AXIS), (start, start + weeks, COLORS["reference"])]))
    rows.append(("Final test", [(0, n_train, AXIS), (n_train, len(index), INK)]))
    for y, (label, spans) in enumerate(reversed(rows)):
        for a, b, color in spans:
            ax.broken_barh([(dates[a], width(a, b))], (y - 0.35, 0.7), color=color, linewidth=0)
    ax.set_yticks(range(len(rows)), [label for label, _ in reversed(rows)])
    ax.xaxis_date()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    handles = [mpl.patches.Patch(color=AXIS, label="Training weeks"),
               mpl.patches.Patch(color=COLORS["reference"], label=f"Validation ({weeks} weeks)"),
               mpl.patches.Patch(color=INK, label="Hold-out (scored once)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title(title)
    return fig


def _model_grid(names):
    """2x2 small multiples, one panel per model. In a fixed order."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 6), sharex=True, sharey=True)
    return fig, dict(zip(names, axes.flat))


def plot_roc(y_true, probas, persistence, labels, title="ROC curves on the hold-out weeks"):
    """ROC curve of each model, with chance (diagonal) and the persistence benchmark (dot)."""
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, axes = _model_grid(list(probas))
    fpr_p = ((persistence == 1) & (y_true == 0)).sum() / (y_true == 0).sum()
    tpr_p = ((persistence == 1) & (y_true == 1)).sum() / (y_true == 1).sum()
    for name, ax in axes.items():
        fpr, tpr, _ = roc_curve(y_true, probas[name])
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle=(0, (6, 4)), linewidth=1, label="Chance")
        ax.plot(fpr, tpr, color=INK, linewidth=1.6, drawstyle="steps-post", label="Model")
        ax.plot(fpr_p, tpr_p, linestyle="none", label="Persistence benchmark", **_marker(COLORS["reference"]))
        ax.set_title(f"{labels[name]} (AUC {roc_auc_score(y_true, probas[name]):.3f})", fontsize=9)
        ax.set_aspect("equal")
        ax.grid(axis="x", color=GRID)
    for ax in list(axes.values())[2:]:
        ax.set_xlabel("False positive rate")
    for ax in list(axes.values())[::2]:
        ax.set_ylabel("True positive rate")
    handles, names = next(iter(axes.values())).get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_permutations(results, labels, title="Permutation test: real hold-out AUC vs AUCs with shuffled outcomes"):
    """Histogram of shuffled AUCs (no signal) with the real AUC of each model."""
    fig, axes = _model_grid(list(results))
    for name, ax in axes.items():
        real, shuffled, p_value = results[name]
        ax.hist(shuffled, bins=30, color=MUTED, edgecolor="white", linewidth=0.5)
        ax.axvline(real, color=INK, linewidth=1.8)
        ax.axvline(0.5, color=INK_2, linestyle=(0, (6, 4)), linewidth=1)
        ax.set_title(f"{labels[name]}: AUC {real:.3f}, p = {p_value:.3f}", fontsize=9)
    for ax in list(axes.values())[2:]:
        ax.set_xlabel("AUC")
    for ax in list(axes.values())[::2]:
        ax.set_ylabel("Shuffles")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def plot_importance(table, labels, title="Permutation importance on the hold-out (drop in AUC when an input is shuffled)"):
    """Lollipop chart. One panel per model, one row per input, sorted by average importance."""
    order = table.mean(axis=1).sort_values().index
    fig, axes = plt.subplots(1, table.shape[1], figsize=(7, 3.4), sharey=True, sharex=True)
    for ax, name in zip(axes, table.columns):
        values = table.loc[order, name]
        y = range(len(order))
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.hlines(y, 0, values, color=MUTED, linewidth=1.2)
        ax.plot(values, y, linestyle="none", **_marker(INK))
        ax.set_title(labels[name], fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_yticks(range(len(order)), [FEATURE_LABELS.get(f, f) for f in order])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def plot_tree_model(tree, features, title="Decision tree selected by walk-forward tuning"):
    """The fitted tree (first levels only) with readable input names."""
    from sklearn.tree import plot_tree

    fig, ax = plt.subplots(figsize=(9, 4.8))
    plot_tree(tree, feature_names=[FEATURE_LABELS.get(f, f) for f in features], class_names=["Cyclical wins", "Defensive wins"], max_depth=3, filled=False, impurity=False, proportion=True, rounded=True, precision=3, fontsize=7, ax=ax)
    ax.set_title(title)
    return fig


# ---------------------------------------------------------------------------
# 5. Robustness figures (06_robustness)
# ---------------------------------------------------------------------------
def plot_robustness(table, labels, chance, title="Hold-out AUC of every variant (grey: 95% range without signal)"):
    """Dot plot: one row per variant, one panel per model. The first row is the result of 05_models."""
    fig, axes = plt.subplots(1, table.shape[1], figsize=(7.4, 4.8), sharex=True, sharey=True)
    rows = np.arange(len(table))
    for ax, name in zip(axes, table.columns):
        ax.axvspan(0.5 - chance, 0.5 + chance, color=SHADE, linewidth=0, zorder=0)
        ax.axvline(0.5, color=INK_2, linestyle=(0, (6, 4)), linewidth=1, zorder=1)
        ax.axvline(table[name].iloc[0], color=COLORS["reference"], linewidth=1.2, zorder=1)
        ax.plot(table[name], rows, linestyle="none", zorder=3, **_marker(INK))
        ax.set_title(labels[name], fontsize=9)
        ax.set_xlabel("AUC")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_yticks(rows, table.index, fontsize=8)
    axes[0].invert_yaxis()
    line = mpl.lines.Line2D([], [], color=COLORS["reference"], linewidth=1.2, label="Result of 05_models")
    fig.legend(handles=[line], loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def plot_regimes(vix, stress, holdout_start, title="Stress weeks found by the Gaussian mixture"):
    """Weekly VIX with the stress regime shaded and the fixed threshold as a dashed line."""
    fig, ax = plt.subplots()
    _shade_weeks(ax, stress, "Stress regime (Gaussian mixture)")
    ax.plot(vix, color=INK, linewidth=1.1, label="VIX (Thursday close)")
    ax.axhline(config.VIX_THRESHOLD, color=INK_2, linestyle=(0, (2, 2)), linewidth=1, label="Threshold 25")
    _mark_holdout(ax, holdout_start)
    ax.set_ylabel("Index points")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title(title)
    return fig


def plot_strategies(returns, always_cyclical, labels, title="Cumulative return on the hold-out, before costs"):
    """Cumulative log return of each model's strategy against always holding the cyclical side."""
    fig, axes = _model_grid(list(labels))
    for name, ax in axes.items():
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.plot(100 * always_cyclical.cumsum(), color=COLORS["cyclical"], linewidth=1.3, label="Always long cyclical")
        ax.plot(100 * returns[name].cumsum(), color=INK, linewidth=1.5, label="Model")
        ax.set_title(labels[name], fontsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in list(axes.values())[::2]:
        ax.set_ylabel("Cumulative log return (%)")
    handles, names = next(iter(axes.values())).get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig