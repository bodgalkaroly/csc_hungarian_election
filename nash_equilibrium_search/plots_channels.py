"""
plots_channels.py -- figures for Task 3 (channel shares) and Task 4 (equilibrium
properties). Colours follow plots.py (fixed order per category, never cycled).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
VARIANT_COLORS = {"none": "#257de0", "loser": "#f47230", "full": "#00b894"}
CAT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def _style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)


def _stacked(ax, labels, shares, cats, title):
    """shares: list (one per bar) of lists (one per category) of fractions."""
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for k, cat in enumerate(cats):
        vals = np.array([s[k] for s in shares])
        ax.bar(x, vals, bottom=bottom, width=0.7, color=CAT_COLORS[k], edgecolor="white",
               linewidth=1.5, label=cat)
        for xi, (b, v) in enumerate(zip(bottom, vals)):
            if v >= 0.07:
                ax.text(xi, b + v / 2, f"{100 * v:.0f}%", ha="center", va="center",
                        fontsize=7, color="white")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _style(ax)


def channel_plot(agg, variants, out):
    from channels import CHANNELS, DRIVEN
    scopes = ("all", "best responses", "cycle moves")
    labels, drv, chan = [], [], []
    for v in variants:
        for s in scopes:
            c = agg[(v, s)]
            labels.append(f"{v}\n{s.replace('best responses', 'best resp.')}")
            drv.append([c["driven:" + k] / c["n"] if c["n"] else 0 for k in DRIVEN])
            chan.append([c["channel:" + k] / c["list_gain"] if c["list_gain"] else 0
                         for k in CHANNELS])
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4))
    _stacked(axes[0], labels, drv, [f"{k}-driven" if k != "mixed" else "mixed" for k in DRIVEN],
             "What a profitable deviation gains: constituency seats, list seats, or both")
    _stacked(axes[1], labels, chan, list(CHANNELS),
             "Deviations gaining list seats: which counterfactual gives the gain")
    fig.suptitle("Channels of profitable deviations in counterexamples (tie order a>b>c)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    path = os.path.join(out, "task3_channel_shares.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def property_plot(means, diffs, props, out):
    """means[prop][variant] = mean over paired instances;
    diffs[prop][(v, w)] = (mean difference, ci_low, ci_high)."""
    variants = ["none", "loser", "full"]
    n = len(props)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6), squeeze=False)
    for k, (key, label) in enumerate(props):
        ax = axes[0][k]
        vals = [means[key][v] for v in variants]
        ax.bar(range(3), vals, color=[VARIANT_COLORS[v] for v in variants], width=0.7,
               edgecolor="white", linewidth=1.5)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}" if abs(v) < 0.1 else f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7, color=TEXT)
        ax.set_xticks(range(3))
        ax.set_xticklabels(variants, fontsize=8)
        ax.set_title(label, fontsize=8, color=TEXT, loc="left")
        _style(ax)
        ax = axes[1][k]
        pairs = [("loser", "none"), ("full", "none"), ("full", "loser")]
        for i, pr in enumerate(pairs):
            m, lo, hi = diffs[key][pr]
            ax.errorbar([m], [i], xerr=[[m - lo], [hi - m]], fmt="o", color=VARIANT_COLORS[pr[0]],
                        markersize=6, capsize=3, linewidth=2)
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"{a} − {b}" for a, b in pairs], fontsize=7)
        ax.invert_yaxis()
        if k == 0:
            ax.set_ylabel("paired difference\n(mean, 95% bootstrap CI)", fontsize=8, color=TEXT2)
        _style(ax, "x")
    fig.suptitle("Equilibrium properties per compensation variant (paired instances, tie order a>b>c)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    path = os.path.join(out, "task4_equilibrium_properties.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
