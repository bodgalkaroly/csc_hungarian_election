"""
eq_properties.py -- TASK 4: what do pure Nash equilibria look like under each variant?

Instances: tie-free single-peaked instances from tiefree.py with RANDOM budgets,
d in {3, 4} (--instances per d, default 5,000), own seed (different from Task 1).
Tie order: fixed to the default a > b > c.

For every instance and variant, ALL pure Nash equilibria are enumerated with the fast
checker, and the outcome of every equilibrium is recomputed with model.py (exact rules).
Properties of one equilibrium:
  budget_use          mean over the three parties of (candidates nominated / budget)
  n_candidates        total number of candidates
  contested_share     share of constituencies with >= 2 candidates
  uncontested_share   share with exactly 1 candidate
  empty_share         share with no candidate
  cw_rate             share of constituencies won by the constituency's strict Condorcet
                      winner (pairwise majority over both other parties, from the voters'
                      full rankings); constituencies without a strict Condorcet winner are
                      skipped; an empty seat or a non-running Condorcet winner counts as
                      "not won"
  cw_not_nominated    share of those constituencies where the Condorcet winner did not run
  mid_* / flank_*     the middle party of the axis vs the AVERAGE of the two flank parties:
                      candidates, constituency seats, list seats, total seats
Per instance: mean, min and max over its equilibria. Over instances: each instance counts
once. Paired comparisons use only instances with >= 1 PNE under all three variants:
mean difference of the per-instance means, a 95% bootstrap confidence interval (2,000
resamples of instances, fixed seed), and the shares of instances where the difference is
positive / zero / negative.

Usage:  python eq_properties.py               (5,000 instances per d = 3, 4)
"""

import argparse
import os
import time

import numpy as np

import fast_checker as fast
from model import DEFAULT_ORDER, RANKINGS, VARIANTS, axis_name, order_name, outcome
from report_utils import DEFAULT_OUT, md_table, pct, write_csv, write_section
from tiefree import generate_tiefree

PROPS = [
    ("budget_use", "budget use (candidates / budget)"),
    ("n_candidates", "candidates nominated (total)"),
    ("contested_share", "contested constituencies (share)"),
    ("uncontested_share", "uncontested constituencies (share)"),
    ("empty_share", "empty constituencies (share)"),
    ("cw_rate", "won by Condorcet winner (share)"),
    ("cw_not_nominated", "Condorcet winner not nominated (share)"),
    ("mid_candidates", "middle party: candidates"),
    ("flank_candidates", "flank party (avg): candidates"),
    ("mid_cs", "middle party: constituency seats"),
    ("flank_cs", "flank party (avg): constituency seats"),
    ("mid_ls", "middle party: list seats"),
    ("flank_ls", "flank party (avg): list seats"),
    ("mid_total", "middle party: total seats"),
    ("flank_total", "flank party (avg): total seats"),
]
PLOT_PROPS = [("budget_use", "budget use"), ("uncontested_share", "uncontested share"),
              ("empty_share", "empty share"), ("cw_rate", "Condorcet winner wins"),
              ("mid_total", "middle party seats"), ("flank_total", "flank party seats")]
PAIRS = [("loser", "none"), ("full", "none"), ("full", "loser")]


def condorcet_winner(counts_j):
    """Strict Condorcet winner of one constituency (party index) or None.
    x beats y if strictly more voters rank x above y than y above x."""
    def prefer(x, y):
        return sum(n for r, n in zip(RANKINGS, counts_j) if r.index(x) < r.index(y))
    for x in range(3):
        if all(prefer(x, y) > prefer(y, x) for y in range(3) if y != x):
            return x
    return None


def equilibrium_properties(inst, profile, variant, cw):
    """Properties of one equilibrium profile (tuple of 3 sets). cw: list of Condorcet
    winners per constituency (None if none)."""
    o = outcome(inst, profile, variant, DEFAULT_ORDER)
    d = inst.d
    n_run = [sum(1 for p in range(3) if j in profile[p]) for j in range(d)]
    with_cw = [j for j in range(d) if cw[j] is not None]
    mid, flanks = inst.axis[1], (inst.axis[0], inst.axis[2])
    cand = [len(profile[p]) for p in range(3)]
    cs, ls = o["constituency_seats"], o["list_seats"]
    res = {
        "budget_use": float(np.mean([cand[p] / inst.budgets[p] for p in range(3)])),
        "n_candidates": sum(cand),
        "contested_share": sum(1 for x in n_run if x >= 2) / d,
        "uncontested_share": sum(1 for x in n_run if x == 1) / d,
        "empty_share": sum(1 for x in n_run if x == 0) / d,
        "cw_rate": (sum(1 for j in with_cw if o["winners"][j] == cw[j]) / len(with_cw)
                    if with_cw else np.nan),
        "cw_not_nominated": (sum(1 for j in with_cw if j not in profile[cw[j]]) / len(with_cw)
                             if with_cw else np.nan),
        "mid_candidates": cand[mid], "flank_candidates": np.mean([cand[f] for f in flanks]),
        "mid_cs": cs[mid], "flank_cs": np.mean([cs[f] for f in flanks]),
        "mid_ls": ls[mid], "flank_ls": np.mean([ls[f] for f in flanks]),
        "mid_total": cs[mid] + ls[mid], "flank_total": np.mean([cs[f] + ls[f] for f in flanks]),
    }
    return res


def analyse_instance(inst):
    """{variant: (number of PNE, {prop: array over equilibria})} under a>b>c."""
    game = fast.FastGame(inst)
    tables = game.payoff_tables(DEFAULT_ORDER)
    cw = [condorcet_winner(row) for row in inst.counts]
    out = {}
    for v in VARIANTS:
        eqs = np.argwhere(fast.pne_mask(tables[v]))
        vals = {k: [] for k, _ in PROPS}
        for idx in eqs:
            prof = tuple(set(game.strategies[p][idx[p]]) for p in range(3))
            for k, x in equilibrium_properties(inst, prof, v, cw).items():
                vals[k].append(x)
        out[v] = (len(eqs), {k: np.array(x, dtype=float) for k, x in vals.items()})
    return out


def bootstrap_ci(x, rng, reps=2000):
    means = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--instances", type=int, default=5000, help="instances per d")
    ap.add_argument("--seed", type=int, default=3030)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    t0 = time.time()
    for d in args.d:
        for i in range(args.instances):
            inst, vmax, _ = generate_tiefree(args.seed, d, i, "random")
            res = analyse_instance(inst)
            for v in VARIANTS:
                n, vals = res[v]
                row = {"d": d, "i": i, "vmax": vmax, "axis": axis_name(inst.axis),
                       "k_a": inst.budgets[0], "k_b": inst.budgets[1], "k_c": inst.budgets[2],
                       "variant": v, "n_pne": n}
                for k, _ in PROPS:
                    x = vals[k][~np.isnan(vals[k])] if n else np.array([])
                    row[f"{k}_mean"] = float(x.mean()) if x.size else ""
                    row[f"{k}_min"] = float(x.min()) if x.size else ""
                    row[f"{k}_max"] = float(x.max()) if x.size else ""
                rows.append(row)
            if (i + 1) % 1000 == 0:
                print(f"  d={d}: {i + 1} instances ({time.time() - t0:.0f}s)", flush=True)
    write_csv(os.path.join(args.out, "task4_instances.csv"), rows)

    # ---- unpaired overview -------------------------------------------------------------
    n_inst = len(rows) // len(VARIANTS)
    over = []
    for v in VARIANTS:
        sel = [r for r in rows if r["variant"] == v]
        has = [r for r in sel if r["n_pne"] > 0]
        over.append([v, len(sel), pct(len(has), len(sel)),
                     f"{np.mean([r['n_pne'] for r in has]):.1f}" if has else "n/a",
                     f"{np.median([r['n_pne'] for r in has]):.0f}" if has else "n/a"])

    # ---- paired comparison --------------------------------------------------------------
    by_inst = {}
    for r in rows:
        by_inst.setdefault((r["d"], r["i"]), {})[r["variant"]] = r
    paired = [x for x in by_inst.values() if all(x[v]["n_pne"] > 0 for v in VARIANTS)]
    rng = np.random.default_rng(args.seed)
    means, diffs, tab = {}, {}, []
    for k, label in PROPS:
        ok = [x for x in paired if all(x[v][f"{k}_mean"] != "" for v in VARIANTS)]
        vals = {v: np.array([x[v][f"{k}_mean"] for x in ok], dtype=float) for v in VARIANTS}
        means[k] = {v: float(vals[v].mean()) if len(ok) else np.nan for v in VARIANTS}
        diffs[k] = {}
        line = [label, len(ok)] + [f"{means[k][v]:.3f}" for v in VARIANTS]
        for a, b in PAIRS:
            dlt = vals[a] - vals[b]
            if len(dlt) == 0:
                diffs[k][(a, b)] = (np.nan, np.nan, np.nan)
                line.append("n/a")
                continue
            lo, hi = bootstrap_ci(dlt, rng)
            diffs[k][(a, b)] = (float(dlt.mean()), lo, hi)
            pos, neg = (dlt > 1e-12).mean(), (dlt < -1e-12).mean()
            line.append(f"{dlt.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] "
                        f"(+{100 * pos:.0f}% / ={100 * (1 - pos - neg):.0f}% / −{100 * neg:.0f}%)")
        tab.append(line)

    # per-d differences for the hypothesis variables
    hyp = [("budget_use", "budget use"), ("uncontested_share", "uncontested share"),
           ("cw_rate", "Condorcet winner wins")]
    tab_d = []
    for d in args.d:
        sub = [x for x in paired if x["none"]["d"] == d]
        for k, label in hyp:
            ok = [x for x in sub if all(x[v][f"{k}_mean"] != "" for v in VARIANTS)]
            line = [d, label, len(ok)]
            for a, b in PAIRS:
                dlt = np.array([x[a][f"{k}_mean"] - x[b][f"{k}_mean"] for x in ok], dtype=float)
                line.append(f"{dlt.mean():+.3f}" if len(dlt) else "n/a")
            tab_d.append(line)

    def verdict(k, sign):
        out = []
        for a, b in (("loser", "none"), ("full", "none")):
            m, lo, hi = diffs[k][(a, b)]
            if np.isnan(m):
                out.append(f"{a} vs none: n/a")
            elif (sign > 0 and lo > 0) or (sign < 0 and hi < 0):
                out.append(f"{a} vs none: supported ({m:+.3f})")
            elif (sign > 0 and hi < 0) or (sign < 0 and lo > 0):
                out.append(f"{a} vs none: opposite ({m:+.3f})")
            else:
                out.append(f"{a} vs none: not significant ({m:+.3f})")
        return "; ".join(out)

    text = [
        "## Task 4: properties of pure Nash equilibria\n",
        f"{n_inst:,} tie-free single-peaked instances with random budgets "
        f"({', '.join(f'd={d}: {args.instances:,}' for d in args.d)}), seed {args.seed}, "
        f"tie order fixed to {order_name(DEFAULT_ORDER)}. All PNE enumerated; each equilibrium's "
        "outcome recomputed with model.py.\n",
        md_table(["variant", "instances", "with ≥1 PNE", "mean #PNE (if any)", "median #PNE"],
                 over),
        f"\n**Paired comparison** over the {len(paired):,} instances that have at least one PNE "
        "under all three variants. Columns 'none / loser / full' are means of the per-instance "
        "mean over equilibria; differences give mean [95% bootstrap CI] (share of instances "
        "with a positive / zero / negative difference). Shares are per constituency, seats and "
        "candidates per party. 'N' can be smaller for the Condorcet rows (instances without "
        "any strict Condorcet winner are skipped).\n",
        md_table(["property", "N", "none", "loser", "full"] + [f"{a} − {b}" for a, b in PAIRS],
                 tab),
        "\nPaired mean differences by d (hypothesis variables):\n",
        md_table(["d", "property", "N"] + [f"{a} − {b}" for a, b in PAIRS], tab_d),
        "\n**Hypothesis check** (a 95% CI that excludes 0 counts as support):\n",
        f"- parties nominate more candidates (budget use up): {verdict('budget_use', +1)}",
        f"- fewer uncontested constituencies: {verdict('uncontested_share', -1)}",
        f"- the Condorcet winner wins less often: {verdict('cw_rate', -1)}",
        f"\nRun time: {(time.time() - t0) / 60:.1f} min.\n",
    ]
    write_section(args.out, "summary_task4.md", "\n".join(text))
    print("\n".join(text))
    import plots_channels
    print("plot:", plots_channels.property_plot(means, diffs, PLOT_PROPS, args.out))


if __name__ == "__main__":
    main()
