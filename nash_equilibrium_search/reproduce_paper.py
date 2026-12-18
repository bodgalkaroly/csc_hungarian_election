"""
reproduce_paper.py -- checks the nomination-game results stated in the paper.

  python reproduce_paper.py          Propositions 1, 4 and 5 are recomputed; the results of
                                     the 120,000-instance search are read from the saved file
                                     results/reproduce_paper_search.json. Takes seconds.
  python reproduce_paper.py --full   also re-runs the search (seed 2026) and rewrites that file.

Every claim is printed with PASS or FAIL; the exit code is 1 if anything fails. The numbers
in the section "Numbers stated in the paper" are copied from the paper and are only compared
with the computed ones, never used to compute anything.

Notation: 'a>b>c' is the tie order a >> b >> c. A profile of one-candidate strategies such as
(2,1,1) means: a runs in constituency 2, b in 1, c in 1. Seats are total seats (constituency
seats + list seats) of a, b, c.
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

# One thread per process for the matrix products: the search is parallelised over processes.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import fast_checker as fast                                                     # noqa: E402
import simple_checker as simple                                                 # noqa: E402
import witness                                                                  # noqa: E402
from model import (DEFAULT_ORDER, PARTIES, TIE_ORDERS, VARIANTS, Instance,      # noqa: E402
                   order_name, outcome, payoffs)
from search_tiefree import pne_counts_all                                       # noqa: E402
from tiefree import canonical_key, generate_tiefree, is_tie_free                # noqa: E402

SAVED = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "results", "reproduce_paper_search.json")
SEED = 2026
INSTANCES = 30000                                  # per setting
SETTINGS = [(3, "random"), (3, "equal"), (4, "random"), (4, "equal")]

# ------------------------------------------------------------------------------------------
# Numbers stated in the paper
# ------------------------------------------------------------------------------------------

BUDGETS_1 = {"a": 1, "b": 1, "c": 1}
PROP1_VOTERS = {"abc": 3, "bca": 2, "cab": 2}      # the same 7 voters in both constituencies

# "pne": number of PNE claimed under EVERY tie order, per compensation rule.
# "cycle": profiles of the cycle and the seats claimed in each of them (the last move leads
# back to the first profile).
EXAMPLES = [
    {"name": "Proposition 1", "what": "no compensation, unrestricted preferences",
     "instance": {"d": 2, "axis": "unrestricted", "budgets": BUDGETS_1,
                  "constituencies": [PROP1_VOTERS, PROP1_VOTERS]},
     "pne": {"none": 0}},
    {"name": "Proposition 4", "what": "loser-only compensation, axis a-c-b",
     "instance": {"d": 2, "axis": "a-c-b", "budgets": BUDGETS_1,
                  "constituencies": [{"acb": 1, "cab": 2, "cba": 2},
                                     {"bca": 1, "cab": 3, "cba": 1}]},
     "list_votes": [1, 1, 8],
     "pne": {"none": 6, "loser": 0, "full": 4},
     "cycle_rule": "loser",
     "cycle": [((1, 1, 1), (0, 0, 3)), ((2, 1, 1), (1, 0, 3)), ((2, 2, 1), (1, 1, 2)),
               ((2, 2, 2), (0, 0, 3)), ((1, 2, 2), (1, 0, 3)), ((1, 1, 2), (1, 1, 2))]},
    {"name": "Proposition 5", "what": "full compensation, axis b-a-c",
     "instance": {"d": 3, "axis": "b-a-c", "budgets": BUDGETS_1,
                  "constituencies": [{"abc": 3, "cab": 2}, {"abc": 3, "acb": 1},
                                     {"abc": 1, "bac": 1, "cab": 3}]},
     "list_votes": [8, 1, 5],
     "pne": {"none": 6, "loser": 8, "full": 0},
     "cycle_rule": "full",
     "cycle": [((1, 3, 2), (2, 2, 2)), ((3, 3, 2), (3, 0, 2)), ((3, 1, 2), (2, 2, 2)),
               ((1, 1, 2), (3, 0, 2))]},
]

PAPER_FAILURES = {                                 # setting -> failures per rule
    "d3-random": {"none": 0, "loser": 106, "full": 131},
    "d3-equal": {"none": 0, "loser": 35, "full": 617},
    "d4-random": {"none": 0, "loser": 29, "full": 29},
    "d4-equal": {"none": 0, "loser": 9, "full": 37},
}
PAPER_TOTAL = {"none": 0, "loser": 179, "full": 814}

# ------------------------------------------------------------------------------------------
# PASS / FAIL bookkeeping
# ------------------------------------------------------------------------------------------

RESULTS = []                                       # (ok, text) of every claim checked


def check(ok, text):
    RESULTS.append((bool(ok), text))
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}")


# ------------------------------------------------------------------------------------------
# Propositions 1, 4 and 5
# ------------------------------------------------------------------------------------------

def check_example(ex):
    inst = Instance.from_dict(ex["instance"])
    inst.check()
    print(f"\n{ex['name']} ({ex['what']})")
    print("  " + inst.describe().replace("\n", "\n  "))
    V = inst.list_votes()
    if "list_votes" in ex:
        check(V == ex["list_votes"], f"list votes (a, b, c) = {tuple(V)}")
    check(is_tie_free(inst), "no plurality or head-to-head tie for any set of running parties")

    print("\n  number of PNE per tie order (fast checker):")
    print("    rule  " + "".join(f"{order_name(o):>8}" for o in TIE_ORDERS))
    counts, _ = pne_counts_all(inst)
    for rule in VARIANTS:
        print(f"    {rule:<6}" + "".join(f"{n:>8}" for n in counts[rule]))
    slow = {rule: [len(simple.equilibria(inst, rule, o)[1]) for o in TIE_ORDERS]
            for rule in VARIANTS}
    check(slow == counts, "the simple reference checker gives the same counts")
    for rule, n in ex["pne"].items():
        check(counts[rule] == [n] * 6, f"{n} PNE under '{rule}' for all 6 tie orders")
    if "cycle" in ex:
        check_cycle(inst, ex["cycle_rule"], ex["cycle"])


def check_cycle(inst, rule, cycle):
    """Walk through the cycle: one party moves at a time, the seats are the paper's, the
    mover strictly gains. Checked under every tie order, printed once."""
    def seats_of(places, order):
        return payoffs(inst, tuple({j - 1} for j in places), rule, order)

    print(f"\n  cycle under '{rule}':")
    gains = []
    seats_ok = {o: True for o in TIE_ORDERS}
    moves_ok = True
    for step, (places, claimed) in enumerate(cycle):
        after, _ = cycle[(step + 1) % len(cycle)]
        movers = [p for p in range(3) if places[p] != after[p]]
        if len(movers) != 1:
            moves_ok = False
            continue
        p = movers[0]
        for o in TIE_ORDERS:
            seats_ok[o] &= seats_of(places, o) == claimed
            moves_ok &= seats_of(after, o)[p] > seats_of(places, o)[p]
        now, then = seats_of(places, DEFAULT_ORDER), seats_of(after, DEFAULT_ORDER)
        gains.append(then[p] - now[p])
        print(f"    {places} seats {now}  --  {PARTIES[p]}: {places[p]} -> {after[p]}"
              f"  -->  {after} seats {then}   {PARTIES[p]} gains {gains[-1]}")
    check(all(seats_ok.values()), "seats in every profile of the cycle as in the paper, "
                                  "for all 6 tie orders")
    check(moves_ok, "every step is one party moving and strictly gaining, for all 6 tie orders")
    print(f"         seats gained by the movers: {gains}")


# ------------------------------------------------------------------------------------------
# Section "How common are failures?"
# ------------------------------------------------------------------------------------------

def cycle_has_list_only_move(inst, rule):
    """Follow best responses (tie order a >> b >> c, round-robin, starting from 'nobody runs')
    until a profile repeats. Does the resulting cycle contain a move that pays only through
    list seats, i.e. the mover's constituency seats do not increase? Seats come from model.py."""
    game = fast.FastGame(inst)
    U = game.payoff_tables(DEFAULT_ORDER, (rule,))[rule]
    steps = witness.improvement_cycle(game, U)
    for prof, p, new_strategy in steps:
        new = list(prof)
        new[p] = new_strategy
        before, after = (
            outcome(inst, tuple(set(game.strategies[q][s[q]]) for q in range(3)), rule)
            for s in (prof, new))
        assert after["payoffs"][p] > before["payoffs"][p]
        if after["constituency_seats"][p] <= before["constituency_seats"][p]:
            return True
    return False


def search_chunk(job):
    """Instances first .. last-1 of one setting. Every instance has its own random stream
    (seed, d, budget mode, i), so the result does not depend on how the work is split."""
    d, mode, first, last = job
    failures = []
    for i in range(first, last):
        inst, _, _ = generate_tiefree(SEED, d, i, mode)
        counts, _ = pne_counts_all(inst)
        for rule in VARIANTS:
            if max(counts[rule]) == 0:             # no PNE under any of the 6 tie orders
                failures.append({
                    "setting": f"d{d}-{mode}", "i": i, "rule": rule,
                    "pne_without_compensation": min(counts["none"]) > 0,    # under all 6
                    "list_only_move_in_cycle": cycle_has_list_only_move(inst, rule),
                    "key": repr((rule, canonical_key(inst)))})
    return last - first, failures


def run_search(instances=INSTANCES, processes=1, chunk=500, log=print):
    """Run the search and return its summary (a dict that can be written to JSON)."""
    jobs = [(d, mode, s, min(s + chunk, instances))
            for d, mode in SETTINGS for s in range(0, instances, chunk)]
    total, done, failures, t0 = instances * len(SETTINGS), 0, [], time.time()
    if processes == 1:
        results = map(search_chunk, jobs)
    else:
        pool = Pool(processes)
        results = pool.imap_unordered(search_chunk, jobs)
    for k, (n, found) in enumerate(results):
        done += n
        failures += found
        if (k + 1) % 24 == 0:
            log(f"  {done:,} / {total:,} instances, {time.time() - t0:.0f}s", flush=True)
    if processes > 1:
        pool.close()
        pool.join()
    return {
        "seed": SEED, "instances_per_setting": instances,
        "failures": {f"d{d}-{mode}": {rule: sum(f["setting"] == f"d{d}-{mode}"
                                                and f["rule"] == rule for f in failures)
                                      for rule in VARIANTS} for d, mode in SETTINGS},
        "failures_total": len(failures),
        "failures_distinct": len({f["key"] for f in failures}),
        "failures_with_pne_without_compensation":
            sum(f["pne_without_compensation"] for f in failures),
        "cycles_with_list_only_move": sum(f["list_only_move_in_cycle"] for f in failures),
    }


def check_search(s, source):
    print(f"\nHow common are failures? ({source})")
    print(f"  seed {s['seed']}, {s['instances_per_setting']:,} instances per setting, "
          f"{s['instances_per_setting'] * len(SETTINGS):,} in total")
    check(s["seed"] == SEED and s["instances_per_setting"] == INSTANCES,
          "seed 2026, 30,000 instances per setting")
    print("\n  failures (no PNE under any of the 6 tie orders):")
    print(f"    {'setting':<12}" + "".join(f"{rule:>8}" for rule in VARIANTS))
    for name, row in s["failures"].items():
        print(f"    {name:<12}" + "".join(f"{row[rule]:>8}" for rule in VARIANTS))
    total = {rule: sum(row[rule] for row in s["failures"].values()) for rule in VARIANTS}
    print(f"    {'total':<12}" + "".join(f"{total[rule]:>8}" for rule in VARIANTS))
    for name, claimed in PAPER_FAILURES.items():
        check(s["failures"][name] == claimed, f"table row {name}: {claimed}")
    check(total == PAPER_TOTAL, f"table total: {PAPER_TOTAL}")
    n = s["failures_total"]
    print()
    check(n == sum(PAPER_TOTAL.values()), f"{n} failures in total "
                                          f"({s['failures_distinct']} distinct instances)")
    k = s["failures_with_pne_without_compensation"]
    check(k == n, f"paired check: {k} of {n} failures have a PNE under no compensation, "
                  "under all 6 tie orders")
    k = s["cycles_with_list_only_move"]
    check(k == n, f"cycles: {k} of {n} best-response cycles contain a move that pays only "
                  "through list seats")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="re-run the 120,000-instance search")
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="parallel processes for --full (default: half of the CPU cores); "
                         "does not change the results")
    args = ap.parse_args()

    for ex in EXAMPLES:
        check_example(ex)

    if args.full:
        print(f"\nRe-running the search with {args.processes} process(es) ...", flush=True)
        t0 = time.time()
        summary = run_search(processes=args.processes)
        check_search(summary, f"recomputed in {(time.time() - t0) / 60:.1f} min")
        with open(SAVED, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=1)
            f.write("\n")
    else:
        with open(SAVED, encoding="utf-8") as f:
            summary = json.load(f)
        check_search(summary, "read from the saved file, NOT recomputed; use --full to re-run")

    failed = [text for ok, text in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed.")
    for text in failed:
        print("  FAILED: " + text)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
