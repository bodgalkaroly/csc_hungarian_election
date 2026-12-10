"""
experiments.py -- command-line entry point.

Sub-commands
  benchmark    time the full analysis (3 variants x 6 tie orders) for each d
  run          random instances: CSV, counterexample JSON, plots, summary, witnesses
  exhaustive   every instance with d constituencies and 1..N voters per constituency
  plot         redraw the plots and summary from an existing results CSV
  report       print the witness report for one saved counterexample

Examples
  python experiments.py benchmark --d-min 3 --d-max 7
  python experiments.py run --d-min 3 --d-max 7 --instances 200 --vmin 3 --vmax 15 --seed 1
  python experiments.py run --instances 500 --vmin 1 --vmax 6 --dist dirichlet --alpha 0.5
  python experiments.py exhaustive --d 3 --max-voters 3
  python experiments.py report results/counterexamples.json --index 0

Definitions used in the output
  For each instance and compensation variant we analyse all 6 tie-breaking orders.
  status 'all'  : an equilibrium exists under every order
         'some' : under some orders but not all       (-> partial_counterexamples.json)
         'none' : under no order at all               (-> counterexamples.json)
  'pne'  = pure Nash equilibrium, 'dev1' = one-candidate-deviation equilibrium.
"""

import argparse
import csv
import json
import os
import statistics
import time

import numpy as np

import fast_checker as fast
import plots
import witness
from generate import exhaustive_instances, generate
from model import (AXES, DEFAULT_ORDER, PARTIES, TIE_ORDERS, VARIANTS, Instance, axis_name,
                   order_name)
from strategies import enumerate_strategies

NOTIONS = ("pne", "dev1")
CSV_FIELDS = [
    "instance", "seed", "d", "i", "dist", "axis", "k_a", "k_b", "k_c", "n_voters",
    "n_profiles", "variant",
    "n_pne", "out_pne", "min_pne", "max_pne", "orders_pne", "pne_status",
    "n_dev1", "out_dev1", "min_dev1", "max_dev1", "orders_dev1", "dev1_status",
    "seconds",
]


# ------------------------------------------------------------------------------------------
# Analysis of one instance -> CSV rows and counterexample records
# ------------------------------------------------------------------------------------------

def rows_for_instance(inst, res, meta, seconds):
    rows = []
    n_profiles = int(np.prod([len(enumerate_strategies(inst.d, k)) for k in inst.budgets]))
    for v, per_order in res.items():
        row = dict(meta, d=inst.d, axis=axis_name(inst.axis), k_a=inst.budgets[0],
                   k_b=inst.budgets[1], k_c=inst.budgets[2], n_voters=inst.total_voters(),
                   n_profiles=n_profiles, variant=v, seconds=round(seconds, 4))
        for nt in NOTIONS:
            counts = [per_order[o][f"n_{nt}"] for o in TIE_ORDERS]
            row[f"n_{nt}"] = per_order[DEFAULT_ORDER][f"n_{nt}"]
            row[f"out_{nt}"] = per_order[DEFAULT_ORDER][f"out_{nt}"]
            row[f"min_{nt}"] = min(counts)
            row[f"max_{nt}"] = max(counts)
            row[f"orders_{nt}"] = sum(1 for c in counts if c > 0)
            row[f"{nt}_status"] = fast.status(counts)
        rows.append(row)
    return rows


def size_key(inst):
    """Smaller is better: fewest constituencies, then fewest voters, then smallest budgets."""
    return (inst.d, inst.total_voters(), sum(inst.budgets))


class Collector:
    """Keeps the counterexamples, the partial ones, and the smallest one per (variant, notion)."""

    def __init__(self, outdir):
        self.outdir = outdir
        self.full, self.partial = [], []
        self.smallest = {}

    def add(self, inst, res, meta):
        for v, per_order in res.items():
            for nt in NOTIONS:
                counts = {order_name(o): per_order[o][f"n_{nt}"] for o in TIE_ORDERS}
                st = fast.status(list(counts.values()))
                if st == "all":
                    continue
                rec = dict(meta, variant=v, notion=nt, status=st, equilibria_per_order=counts,
                           instance=inst.to_dict())
                if st == "none":
                    self.full.append(rec)
                    key = (v, nt)
                    if key not in self.smallest or size_key(inst) < size_key(self.smallest[key][0]):
                        self.smallest[key] = (inst, rec)
                        print(f"  ** new smallest counterexample ({v}, {nt}): d={inst.d}, "
                              f"{inst.total_voters()} voters [{meta.get('instance')}]")
                else:
                    self.partial.append(rec)

    def save(self):
        for name, data in (("counterexamples.json", self.full),
                           ("partial_counterexamples.json", self.partial)):
            with open(os.path.join(self.outdir, name), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)


# ------------------------------------------------------------------------------------------
# Summary, reports
# ------------------------------------------------------------------------------------------

def summary_table(rows):
    lines = []
    head = (f"{'variant':>8} {'d':>3} {'N':>6} | {'noPNE a>b>c':>11} {'PNE none':>9} "
            f"{'PNE some':>9} | {'no1dev a>b>c':>12} {'1dev none':>9} {'1dev some':>9} | "
            f"{'median #PNE':>11}")
    lines += [head, "-" * len(head)]
    variants = [v for v in VARIANTS if any(r["variant"] == v for r in rows)]
    for v in variants:
        for d in sorted({int(r["d"]) for r in rows}):
            sel = [r for r in rows if r["variant"] == v and int(r["d"]) == d]
            if not sel:
                continue
            N = len(sel)

            def share(pred):
                return f"{sum(1 for r in sel if pred(r)) / N:.3f}"

            lines.append(
                f"{v:>8} {d:>3} {N:>6} | "
                f"{share(lambda r: int(r['n_pne']) == 0):>11} "
                f"{share(lambda r: r['pne_status'] == 'none'):>9} "
                f"{share(lambda r: r['pne_status'] == 'some'):>9} | "
                f"{share(lambda r: int(r['n_dev1']) == 0):>12} "
                f"{share(lambda r: r['dev1_status'] == 'none'):>9} "
                f"{share(lambda r: r['dev1_status'] == 'some'):>9} | "
                f"{statistics.median(int(r['n_pne']) for r in sel):>11}")
    return "\n".join(lines)


def report_smallest(collector, outdir, do_shrink):
    if not collector.smallest:
        print("\nNo counterexample (no equilibrium under all 6 tie orders) was found "
              "for any variant / notion.")
        return
    out = []
    for (v, nt), (inst, rec) in sorted(collector.smallest.items()):
        title = f"Smallest counterexample: variant {v}, notion {nt}  [{rec.get('instance')}]"
        if do_shrink:
            print(f"\nShrinking {title} ...")
            inst = witness.shrink(inst, v, nt)
            title += " (after shrinking)"
        cert = os.path.join(outdir, f"certificate_{v}_{nt}.txt")
        text = title + "\n" + witness.full_report(inst, v, nt, certificate_path=cert)
        out.append(text)
        if do_shrink:
            with open(os.path.join(outdir, f"shrunk_{v}_{nt}.json"), "w", encoding="utf-8") as f:
                json.dump(dict(rec, instance=inst.to_dict(), shrunk=True), f, indent=1)
    text = ("\n\n" + "=" * 80 + "\n").join(out)
    print("\n" + text)
    with open(os.path.join(outdir, "smallest_counterexamples.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def finish(rows, collector, outdir, do_shrink):
    collector.save()
    print("\nSummary (shares of instances):")
    table = summary_table(rows)
    print(table)
    with open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f"\nCounterexamples (none of 6 orders): {len(collector.full)} records; "
          f"partial (some orders): {len(collector.partial)} records.")
    if rows:
        for p in plots.make_all(rows, outdir):
            print("plot:", p)
    report_smallest(collector, outdir, do_shrink)


def variants_arg(s):
    return VARIANTS if s == "all" else (s,)


# ------------------------------------------------------------------------------------------
# Sub-commands
# ------------------------------------------------------------------------------------------

def cmd_benchmark(args):
    print("Time for the complete analysis of ONE instance "
          "(3 variants x 6 tie orders, PNE and 1-dev):")
    print(f"{'d':>3} {'profiles (max k)':>17} {'s/inst, k=d-1':>14} "
          f"{'s/inst, random k':>17} {'instances/hour':>15}")
    for d in range(args.d_min, args.d_max + 1):
        worst = generate(args.seed, d, 0, args.vmin, args.vmax)
        worst = Instance(d, worst.axis, (d - 1,) * 3, worst.counts)
        n = len(enumerate_strategies(d, d - 1)) ** 3
        t0 = time.perf_counter()
        for _ in range(args.reps):
            fast.analyse(worst)
        t_worst = (time.perf_counter() - t0) / args.reps
        t0 = time.perf_counter()
        for i in range(args.reps):
            fast.analyse(generate(args.seed, d, i, args.vmin, args.vmax))
        t_rand = (time.perf_counter() - t0) / args.reps
        print(f"{d:>3} {n:>17,} {t_worst:>14.3f} {t_rand:>17.3f} {3600 / t_rand:>15,.0f}")


def cmd_run(args):
    os.makedirs(args.out, exist_ok=True)
    variants = variants_arg(args.variant)
    collector = Collector(args.out)
    rows = []
    csv_path = os.path.join(args.out, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for d in range(args.d_min, args.d_max + 1):
            t_d = time.time()
            for i in range(args.instances):
                inst = generate(args.seed, d, i, args.vmin, args.vmax, args.dist, args.alpha)
                meta = {"instance": f"seed{args.seed}-d{d}-i{i}", "seed": args.seed, "i": i,
                        "dist": args.dist if args.dist == "uniform" else f"dirichlet({args.alpha})"}
                t0 = time.perf_counter()
                _, res = fast.analyse(inst, variants)
                new = rows_for_instance(inst, res, meta, time.perf_counter() - t0)
                writer.writerows(new)
                rows += new
                collector.add(inst, res, meta)
                if (i + 1) % max(1, args.instances // 10) == 0:
                    f.flush()
                    collector.save()
                    print(f"d={d}: {i + 1}/{args.instances} instances "
                          f"({time.time() - t_d:.0f}s)", flush=True)
    print("CSV:", csv_path)
    finish(rows, collector, args.out, args.shrink)


def cmd_exhaustive(args):
    os.makedirs(args.out, exist_ok=True)
    variants = variants_arg(args.variant)
    collector = Collector(args.out)
    rows = []
    csv_path = os.path.join(args.out, "results.csv")
    t_start = time.time()
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for i, inst in enumerate(exhaustive_instances(args.d, args.max_voters)):
            meta = {"instance": f"exh-d{args.d}-v{args.max_voters}-{i}", "seed": "", "i": i,
                    "dist": f"exhaustive(1..{args.max_voters})"}
            t0 = time.perf_counter()
            _, res = fast.analyse(inst, variants)
            new = rows_for_instance(inst, res, meta, time.perf_counter() - t0)
            writer.writerows(new)
            rows += new
            collector.add(inst, res, meta)
            if (i + 1) % 2000 == 0:
                f.flush()
                print(f"{i + 1} instances ({time.time() - t_start:.0f}s)", flush=True)
    print(f"{len(rows) // len(variants)} instances in {time.time() - t_start:.0f}s. CSV:", csv_path)
    finish(rows, collector, args.out, args.shrink)


def cmd_plot(args):
    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(summary_table(rows))
    for p in plots.make_all(rows, os.path.dirname(args.csv) or "."):
        print("plot:", p)


def cmd_report(args):
    with open(args.json, encoding="utf-8") as f:
        recs = json.load(f)
    rec = recs[args.index]
    inst = Instance.from_dict(rec["instance"])
    if args.shrink:
        inst = witness.shrink(inst, rec["variant"], rec["notion"])
    order = tuple(PARTIES.index(x) for x in args.order.split(">"))
    print(witness.full_report(inst, rec["variant"], rec["notion"], order,
                              certificate_path=args.certificate))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--d-min", type=int, default=3)
        p.add_argument("--d-max", type=int, default=7)
        p.add_argument("--vmin", type=int, default=3, help="min voters per constituency")
        p.add_argument("--vmax", type=int, default=15, help="max voters per constituency")
        p.add_argument("--seed", type=int, default=1)

    p = sub.add_parser("benchmark")
    common(p)
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--instances", type=int, default=100, help="instances per value of d")
    p.add_argument("--variant", choices=VARIANTS + ("all",), default="all")
    p.add_argument("--dist", choices=("uniform", "dirichlet"), default="uniform")
    p.add_argument("--alpha", type=float, default=1.0, help="Dirichlet parameter")
    p.add_argument("--out", default="results/run")
    p.add_argument("--shrink", action="store_true",
                   help="minimise the smallest counterexample before reporting it")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("exhaustive")
    p.add_argument("--d", type=int, default=3)
    p.add_argument("--max-voters", type=int, default=2)
    p.add_argument("--variant", choices=VARIANTS + ("all",), default="all")
    p.add_argument("--out", default="results/exhaustive")
    p.add_argument("--shrink", action="store_true")
    p.set_defaults(func=cmd_exhaustive)

    p = sub.add_parser("plot")
    p.add_argument("csv")
    p.set_defaults(func=cmd_plot)

    p = sub.add_parser("report")
    p.add_argument("json")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--order", default="a>b>c")
    p.add_argument("--shrink", action="store_true")
    p.add_argument("--certificate", default=None, help="write a certificate file here")
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
