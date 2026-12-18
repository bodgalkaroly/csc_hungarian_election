"""
search_tiefree.py -- TASK 1: counterexamples among tie-free single-peaked instances.

For every configuration (d, budget mode) we draw tie-free instances (see tiefree.py) and
count the pure Nash equilibria of each instance under every compensation variant
(none / loser / full) and every one of the 6 tie orders, with the exact fast checker.

  counterexample for variant v : no PNE under ALL 6 tie orders
  'some'                       : a PNE under some orders but not all

Paired check: one instance is analysed under all three variants at once, so for every
counterexample we know its number of PNE under the other two variants.

The run for a configuration stops after --instances instances or after --max-minutes
(0 = no time limit), whichever comes first.

Usage:
  python search_tiefree.py                       # d = 3, 4; both budget modes; 30,000 each
  python search_tiefree.py --d 3 --instances 2000 --max-minutes 5
Output (in --out, default results/channels_run):
  task1_instances.csv        one row per instance
  task1_counterexamples.json every DISTINCT counterexample (instance, variant, budget mode,
                             PNE counts per order under all three variants)
  task1_rates.csv, summary_task1.md, summary.md
"""

import argparse
import json
import os
import time

import numpy as np

import fast_checker as fast
from model import TIE_ORDERS, VARIANTS, axis_name, order_name
from report_utils import DEFAULT_OUT, md_table, pct, write_csv, write_section
from tiefree import BUDGET_MODES, canonical_key, generate_tiefree


def pne_counts_all(inst):
    """{variant: [number of PNE under each tie order]} and
    {variant: True if the payoff table differs between some tie orders}."""
    game = fast.FastGame(inst)
    counts = {v: [] for v in VARIANTS}
    first, order_matters = None, {v: False for v in VARIANTS}
    for o in TIE_ORDERS:
        tables = game.payoff_tables(o)
        if first is None:
            first = tables
        for v in VARIANTS:
            counts[v].append(int(fast.pne_mask(tables[v]).sum()))
            if not np.array_equal(tables[v], first[v]):
                order_matters[v] = True
    return counts, order_matters


def run_config(seed, d, mode, n_max, max_minutes, rows, cx_records, seen):
    t0 = time.time()
    i = 0
    while i < n_max and (max_minutes <= 0 or time.time() - t0 < 60 * max_minutes):
        inst, vmax, draws = generate_tiefree(seed, d, i, mode)
        counts, order_matters = pne_counts_all(inst)
        row = {"d": d, "budget_mode": mode, "i": i, "vmax": vmax, "draws": draws,
               "axis": axis_name(inst.axis), "k_a": inst.budgets[0], "k_b": inst.budgets[1],
               "k_c": inst.budgets[2], "n_voters": inst.total_voters()}
        for v in VARIANTS:
            c = counts[v]
            row[f"{v}_pne_default"] = c[0]
            row[f"{v}_pne_min"] = min(c)
            row[f"{v}_pne_max"] = max(c)
            row[f"{v}_status"] = fast.status(c)
            row[f"{v}_order_matters"] = int(order_matters[v])
            if row[f"{v}_status"] == "none":
                key = (v, canonical_key(inst))
                row_cx = {"id": f"d{d}-{mode}-i{i}", "seed": seed, "d": d, "budget_mode": mode,
                          "i": i, "variant": v,
                          "pne_per_order": {w: dict(zip(map(order_name, TIE_ORDERS), counts[w]))
                                            for w in VARIANTS},
                          "instance": inst.to_dict()}
                if key not in seen:
                    seen[key] = row_cx
                    cx_records.append(row_cx)
        rows.append(row)
        i += 1
        if i % 2000 == 0:
            print(f"  d={d} {mode}: {i} instances, {time.time() - t0:.0f}s", flush=True)
    return i, time.time() - t0


def summarise(rows, cx_records, out, seed, timing):
    rate_rows, md_rows = [], []
    for v in VARIANTS:
        for d in sorted({r["d"] for r in rows}):
            for mode in BUDGET_MODES:
                sel = [r for r in rows if r["d"] == d and r["budget_mode"] == mode]
                if not sel:
                    continue
                n = len(sel)
                none = sum(1 for r in sel if r[f"{v}_status"] == "none")
                some = sum(1 for r in sel if r[f"{v}_status"] == "some")
                distinct = sum(1 for c in cx_records
                               if c["variant"] == v and c["d"] == d and c["budget_mode"] == mode)
                om = sum(r[f"{v}_order_matters"] for r in sel)
                rate_rows.append({"variant": v, "d": d, "budget_mode": mode, "instances": n,
                                  "counterexamples": none, "rate": none / n,
                                  "distinct_counterexamples": distinct,
                                  "pne_some_orders_only": some,
                                  "payoffs_depend_on_order": om})
                md_rows.append([v, d, mode, f"{n:,}", none, pct(none, n, 2), distinct, some,
                                pct(om, n)])
    write_csv(os.path.join(out, "task1_rates.csv"), rate_rows)

    # paired check over all counterexample DRAWS (not only distinct ones)
    paired = []
    for v in VARIANTS:
        sel = [r for r in rows if r[f"{v}_status"] == "none"]
        line = [v, len(sel)]
        for w in VARIANTS:
            if w == v:
                line.append("-")
                continue
            all6 = sum(1 for r in sel if r[f"{w}_status"] == "all")
            some = sum(1 for r in sel if r[f"{w}_pne_max"] > 0)
            line.append(f"{all6} / {some}")
        paired.append(line)

    acc = {(d, m): np.mean([r["draws"] for r in rows if r["d"] == d and r["budget_mode"] == m])
           for d in sorted({r["d"] for r in rows}) for m in BUDGET_MODES
           if any(r["d"] == d and r["budget_mode"] == m for r in rows)}
    text = [
        "## Task 1: counterexamples among tie-free single-peaked instances\n",
        f"Seed {seed}. Voter counts per allowed ranking uniform in 0..vmax, vmax uniform in "
        "{2, 4, 6, 9} per instance; only tie-free instances are kept (unique plurality winner "
        "for every running set of >= 2 parties in every constituency). A counterexample has no "
        "PNE under any of the 6 tie orders. 'Distinct' removes repeated draws (identical "
        "instances up to the order of constituencies). The last column is the share of "
        "instances whose payoff table differs between tie orders (possible only through ties "
        "in the list tier).\n",
        md_table(["variant", "d", "budgets", "instances", "counterexamples", "rate", "distinct",
                  "PNE in some orders only", "payoffs depend on tie order"], md_rows),
        "\n**Paired check.** For the counterexamples of each variant (all draws): number that "
        "have a PNE under the other variant in all 6 orders / in at least one order.\n",
        md_table(["counterexample for", "count"] + [f"PNE under {w}" for w in VARIANTS], paired),
        "\nTie-free acceptance: mean number of candidate draws per kept instance: "
        + ", ".join(f"d={d} {m}: {a:.2f}" for (d, m), a in acc.items())
        + ". Run time per configuration: "
        + ", ".join(f"d={d} {m}: {n:,} instances in {s / 60:.1f} min"
                    for (d, m), (n, s) in timing.items()) + ".\n",
    ]
    write_section(out, "summary_task1.md", "\n".join(text))
    print("\n".join(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--modes", nargs="+", default=list(BUDGET_MODES), choices=BUDGET_MODES)
    ap.add_argument("--instances", type=int, default=30000, help="instances per configuration")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="time budget per configuration in minutes (0 = unlimited)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, cx_records, seen, timing = [], [], {}, {}
    for d in args.d:
        for mode in args.modes:
            print(f"configuration d={d}, budgets {mode}", flush=True)
            timing[(d, mode)] = run_config(args.seed, d, mode, args.instances, args.max_minutes,
                                           rows, cx_records, seen)
    write_csv(os.path.join(args.out, "task1_instances.csv"), rows)
    with open(os.path.join(args.out, "task1_counterexamples.json"), "w", encoding="utf-8") as f:
        json.dump(cx_records, f, indent=1)
    summarise(rows, cx_records, args.out, args.seed, timing)


if __name__ == "__main__":
    main()
