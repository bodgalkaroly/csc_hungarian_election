"""
plots.py -- matplotlib figures from the results CSV (list of row dicts).

  share_without_eq_<notion>.png : share of instances WITHOUT an equilibrium as a function
                                  of d, one line per compensation variant; left panel under
                                  the default tie order a>b>c, right panel under none of the
                                  6 orders (= counterexamples).
  equilibrium_counts.png        : distribution of the number of equilibria (profiles) under
                                  a>b>c, per variant (columns) and notion (rows).
"""

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"none": "#257de0", "loser": "#f47230", "full": "#00b894"}
MARKERS = {"none": "o", "loser": "s", "full": "^"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
NOTION_LABEL = {"pne": "pure Nash equilibrium", "dev1": "one-candidate-deviation equilibrium"}


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)


def share_plot(rows, notion, path):
    variants = [v for v in COLORS if any(r["variant"] == v for r in rows)]
    ds = sorted({int(r["d"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    panels = [(f"n_{notion}", "no equilibrium under tie order a>b>c"),
              (f"{notion}_status", "no equilibrium under any of the 6 tie orders")]
    ymax = 0.0
    for ax, (col, title) in zip(axes, panels):
        for v in variants:
            share = []
            for d in ds:
                sel = [r for r in rows if r["variant"] == v and int(r["d"]) == d]
                if col.endswith("status"):
                    bad = sum(1 for r in sel if r[col] == "none")
                else:
                    bad = sum(1 for r in sel if int(r[col]) == 0)
                share.append(bad / len(sel) if sel else float("nan"))
            ymax = max([ymax] + [s for s in share if s == s])
            ax.plot(ds, share, color=COLORS[v], marker=MARKERS[v], markersize=6,
                    linewidth=2, label=v)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("number of constituencies d", color=TEXT2, fontsize=9)
        ax.set_xticks(ds)
        _style(ax)
    axes[0].set_ylabel("share of instances", color=TEXT2, fontsize=9)
    axes[0].set_ylim(-0.02 * max(ymax, 0.05), max(ymax, 0.05) * 1.15)
    n = len(rows) // max(1, len(variants))
    fig.suptitle(f"Instances without a {NOTION_LABEL[notion]} (n = {n} instances)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    axes[1].legend(title="compensation", fontsize=9, title_fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _bin(count):
    """0, 1, 2-3, 4-7, 8-15, ... (powers of two)."""
    if count == 0:
        return 0
    return count.bit_length()  # 1 -> 1, 2-3 -> 2, 4-7 -> 3, ...


def _bin_label(b):
    if b == 0:
        return "0"
    lo, hi = 2 ** (b - 1), 2 ** b - 1
    return str(lo) if lo == hi else f"{lo}-{hi}"


def count_plot(rows, path):
    variants = [v for v in COLORS if any(r["variant"] == v for r in rows)]
    notions = ["pne", "dev1"]
    maxbin = max(_bin(int(r[f"n_{nt}"])) for r in rows for nt in notions)
    bins = list(range(maxbin + 1))
    fig, axes = plt.subplots(len(notions), len(variants),
                             figsize=(3.3 * len(variants), 5.4), sharey="row", squeeze=False)
    for i, nt in enumerate(notions):
        for k, v in enumerate(variants):
            ax = axes[i][k]
            hist = defaultdict(int)
            sel = [r for r in rows if r["variant"] == v]
            for r in sel:
                hist[_bin(int(r[f"n_{nt}"]))] += 1
            ax.bar(bins, [hist[b] / len(sel) for b in bins], width=0.8,
                   color=COLORS[v], edgecolor="white", linewidth=1)
            ax.set_xticks(bins)
            ax.set_xticklabels([_bin_label(b) for b in bins], rotation=60, fontsize=7)
            if i == 0:
                ax.set_title(f"compensation: {v}", fontsize=10, color=TEXT, loc="left")
            if k == 0:
                ax.set_ylabel(f"share of instances\n({'PNE' if nt == 'pne' else '1-dev eq.'})",
                              color=TEXT2, fontsize=9)
            if i == len(notions) - 1:
                ax.set_xlabel("number of equilibrium profiles (tie order a>b>c)",
                              color=TEXT2, fontsize=8)
            _style(ax)
    fig.suptitle("Distribution of the number of equilibria", fontsize=11, color=TEXT,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_all(rows, outdir):
    paths = []
    for nt in ("pne", "dev1"):
        p = f"{outdir}/share_without_eq_{nt}.png"
        share_plot(rows, nt, p)
        paths.append(p)
    p = f"{outdir}/equilibrium_counts.png"
    count_plot(rows, p)
    paths.append(p)
    return paths
