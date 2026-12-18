"""
scaling.py -- TASK 2: what happens when every voter count is multiplied by t?

Scaling argument (none and loser). Multiply every count by t. Then every party's sincere
votes in every constituency, its list votes V_p and its loser compensation are multiplied
by t, so
  * every plurality comparison, hence every constituency winner, is unchanged;
  * every total T_p is multiplied by t, so the Hare quota d*T_p/S is unchanged; floors,
    remainders and their order (including ties) are unchanged, hence so are list seats;
so payoffs and equilibria are identical for every t. Under 'full' the winner surplus
max(0, own - runner_up - 1) is NOT proportional (the '-1' does not scale), so outcomes can
change.

What is checked, for every distinct counterexample of Task 1 and every t in T_VALUES:
  none and loser (always both, whichever variant the instance is a counterexample for):
    - the winner of every constituency for every set of running parties (model.py),
      which fixes the constituency winners in every profile;
    - the complete payoff table for every profile and all 6 tie orders (fast checker);
      with equal winners this also fixes list seats = payoff - constituency seats;
    - hence the equilibrium set; and a model.py spot check on random profiles comparing
      winners, list seats and payoffs directly.
    Any difference stops the run with a report (a bug, or a counterexample to the argument).
  full (for the full counterexamples): is the scaled instance still a counterexample
    (no PNE under all 6 orders)?

Usage:  python scaling.py      (reads results/channels_run/task1_counterexamples.json)
"""

import argparse
import json
import os
import sys

import numpy as np

import fast_checker as fast
from model import TIE_ORDERS, Instance, outcome, plurality_winner, sincere_votes
from report_utils import DEFAULT_OUT, md_table, pct, write_csv, write_section
from strategies import enumerate_strategies

T_VALUES = (2, 3, 5, 10, 100)


def scaled(inst, t):
    return Instance(inst.d, inst.axis, inst.budgets, [[t * x for x in row] for row in inst.counts])


def winner_table(inst, order):
    """Winner in each constituency for each of the 8 running sets (None = nobody runs)."""
    return [[plurality_winner(sincere_votes(row, {p for p in range(3) if (R >> p) & 1}),
                              {p for p in range(3) if (R >> p) & 1}, order)
             for R in range(8)] for row in inst.counts]


def invariance_problems(inst, t, variant, rng, n_spot=20):
    """List of differences between inst and inst scaled by t (empty = invariant)."""
    big = scaled(inst, t)
    problems = []
    g1, g2 = fast.FastGame(inst), fast.FastGame(big)
    for order in TIE_ORDERS:
        if winner_table(inst, order) != winner_table(big, order):
            problems.append(f"constituency winners differ (order {order})")
        U1 = g1.payoff_tables(order, (variant,))[variant]
        U2 = g2.payoff_tables(order, (variant,))[variant]
        if not np.array_equal(U1, U2):
            problems.append(f"payoff table differs (order {order})")
        if not np.array_equal(fast.pne_mask(U1), fast.pne_mask(U2)):
            problems.append(f"equilibrium set differs (order {order})")
    # spot check with the exact reference rules
    strats = [enumerate_strategies(inst.d, k) for k in inst.budgets]
    for _ in range(n_spot):
        prof = tuple(set(strats[p][rng.integers(len(strats[p]))]) for p in range(3))
        order = TIE_ORDERS[rng.integers(6)]
        o1, o2 = outcome(inst, prof, variant, order), outcome(big, prof, variant, order)
        for key in ("winners", "list_seats", "payoffs"):
            if o1[key] != o2[key]:
                problems.append(f"model.py {key} differ for profile {prof}")
    return problems


def is_counterexample(inst, variant):
    game = fast.FastGame(inst)
    return all(not fast.pne_mask(game.payoff_tables(o, (variant,))[variant]).any()
               for o in TIE_ORDERS)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    with open(os.path.join(args.out, "task1_counterexamples.json"), encoding="utf-8") as f:
        records = json.load(f)
    rng = np.random.default_rng(args.seed)

    rows = []
    for n, rec in enumerate(records):
        inst = Instance.from_dict(rec["instance"])
        for t in T_VALUES:
            row = {"id": rec["id"], "counterexample_for": rec["variant"], "d": inst.d,
                   "budget_mode": rec["budget_mode"], "t": t}
            for v in ("none", "loser"):
                problems = invariance_problems(inst, t, v, rng)
                row[f"{v}_invariant"] = int(not problems)
                if problems:
                    print(f"\nSCALING VIOLATION: instance {rec['id']}, variant {v}, t={t}:")
                    print("  " + "\n  ".join(problems[:10]))
                    print(json.dumps(rec["instance"]))
                    write_csv(os.path.join(args.out, "task2_scaling.csv"), rows + [row])
                    sys.exit(1)
            if rec["variant"] == "full":
                row["full_still_counterexample"] = int(is_counterexample(scaled(inst, t), "full"))
            else:
                row["full_still_counterexample"] = ""
            rows.append(row)
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(records)} counterexamples checked", flush=True)
    write_csv(os.path.join(args.out, "task2_scaling.csv"), rows)

    full_ids = [r for r in records if r["variant"] == "full"]
    tab = []
    for t in T_VALUES:
        sel = [r for r in rows if r["t"] == t and r["counterexample_for"] == "full"]
        still = sum(r["full_still_counterexample"] for r in sel)
        tab.append([t, len(sel), still, pct(still, len(sel))])
    n_checks = len(rows)
    text = [
        "## Task 2: scaling all voter counts by t\n",
        f"Checked {len(records)} distinct counterexamples x t in {list(T_VALUES)}. Under **none** "
        "and **loser**, constituency winners (for every running set), the full payoff table "
        "(every profile, all 6 tie orders), the equilibrium set, and a model.py spot check of "
        f"winners, list seats and payoffs were identical in all {n_checks} (instance, t) cases "
        "for both variants: no violation of the scaling argument.\n",
        f"Under **full**, of the {len(full_ids)} full counterexamples, the number that are still "
        "counterexamples after scaling:\n",
        md_table(["t", "full counterexamples", "still no PNE (all 6 orders)", "share"], tab),
    ]
    write_section(args.out, "summary_task2.md", "\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
