"""
crosscheck.py -- compare the fast numpy checker with the simple loop-based checker.

For each random instance, every variant and every tie-breaking order, it checks that
  * the full payoff tables agree entry by entry,
  * the SETS of pure Nash equilibria agree,
  * the SETS of one-candidate-deviation equilibria agree.

Usage:  python crosscheck.py --instances 500 --d-min 2 --d-max 4 --vmin 1 --vmax 6
Small voter numbers are used on purpose: they produce many ties, which is where bugs hide.
"""

import argparse
import time
from itertools import product

import numpy as np

import fast_checker as fast
import simple_checker as simple
from generate import generate
from model import TIE_ORDERS, VARIANTS, order_name


def crosscheck_instance(inst, variants=VARIANTS, orders=TIE_ORDERS):
    """Return a list of human-readable mismatch descriptions (empty = all good)."""
    problems = []
    game, res = fast.analyse(inst, variants, orders, keep_tables=True)
    sets = [[frozenset(S) for S in strats] for strats in game.strategies]
    for order in orders:
        for v in variants:
            U_simple, pne_simple, dev1_simple = simple.equilibria(inst, v, order)
            entry = res[v][order]
            U = entry["U"]
            pne_fast, dev1_fast = set(), set()
            for idx in product(*(range(n) for n in game.n)):
                prof = tuple(sets[p][idx[p]] for p in range(3))
                fast_u = tuple(int(U[(p,) + idx]) for p in range(3))
                if fast_u != U_simple[prof]:
                    problems.append(f"{v} {order_name(order)} payoff {prof}: "
                                    f"fast {fast_u} simple {U_simple[prof]}")
                if entry["pne"][idx]:
                    pne_fast.add(prof)
                if entry["dev1"][idx]:
                    dev1_fast.add(prof)
            if len(U_simple) != int(np.prod(game.n)):
                problems.append(f"{v} {order_name(order)}: different number of profiles")
            if pne_fast != pne_simple:
                problems.append(f"{v} {order_name(order)}: PNE sets differ "
                                f"({len(pne_fast)} vs {len(pne_simple)})")
            if dev1_fast != dev1_simple:
                problems.append(f"{v} {order_name(order)}: 1-dev sets differ "
                                f"({len(dev1_fast)} vs {len(dev1_simple)})")
            if entry["n_pne"] != len(pne_simple) or entry["n_dev1"] != len(dev1_simple):
                problems.append(f"{v} {order_name(order)}: counts differ")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", type=int, default=200, help="instances per d")
    ap.add_argument("--d-min", type=int, default=2)
    ap.add_argument("--d-max", type=int, default=4)
    ap.add_argument("--vmin", type=int, default=1)
    ap.add_argument("--vmax", type=int, default=6)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    total, bad = 0, 0
    for d in range(args.d_min, args.d_max + 1):
        t0 = time.time()
        for i in range(args.instances):
            dist = "uniform" if i % 2 == 0 else "dirichlet"
            inst = generate(args.seed, d, i, args.vmin, args.vmax, dist, alpha=0.5)
            problems = crosscheck_instance(inst)
            total += 1
            if problems:
                bad += 1
                print(f"MISMATCH d={d} i={i}:", *problems[:5], sep="\n  ")
        print(f"d={d}: {args.instances} instances checked in {time.time() - t0:.1f}s")
    print(f"\n{total} instances x {len(VARIANTS)} variants x {len(TIE_ORDERS)} orders; "
          f"{bad} with mismatches.")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
