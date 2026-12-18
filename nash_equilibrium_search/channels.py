"""
channels.py -- TASK 3: through which channel do profitable deviations work?

For every distinct counterexample of Task 1 (and its variant), with the exact outcome table
of every profile (profile_outcomes.py, model.py rules) under one tie order (default
a>b>c), we list EVERY strictly profitable unilateral deviation: profile S, party p, new
strategy S'_p with payoff_p(S'_p, S_-p) > payoff_p(S). For each deviation we record

  delta cs  = change of p's constituency seats,   delta ls = change of p's list seats
  driven    : 'constituency' if delta ls <= 0
              'list'         if delta cs <= 0   (includes SACRIFICES: delta cs < 0)
              'mixed'        if both are > 0
  move type : add / withdraw / move one candidate / larger change
  new candidates: outcome in the constituencies p enters: all win / all lose / mixed /
              none (pure withdrawal); whether p enters a constituency a rival was winning,
              and whether it enters one where a rival ran unopposed (old profile)

If delta ls > 0, the list-seat gain is classified by two counterfactuals, computed with the
exact largest-remainder rule (model.largest_remainder) and the same tie order:
  OWN channel ('farming')        : p's NEW total list votes, rivals' OLD totals
  RIVAL channel ('suppression')  : p's OLD total, rivals' NEW totals
A channel "gives the gain" if it gives p more list seats than p had before.
  farming-only / suppression-only / both / joint-only (neither alone, only together).
We also record whether a channel reproduces the WHOLE gain, a per-rival counterfactual
(only rival q's total changes), and the change of the rivals' totals split into
loser-compensation and winner-surplus parts (the surplus part is non-zero only under full).

Besides all profitable deviations we report best responses only (deviations reaching p's
maximal payoff given S_-p), and the moves of one best-response cycle per counterexample
(witness.improvement_cycle: round-robin best responses from the empty profile).

Usage:  python channels.py          (reads results/channels_run/task1_counterexamples.json)
        python channels.py --orders all     (repeat for all 6 tie orders)
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

import fast_checker as fast
import witness
from known_examples import known_instance
from model import (DEFAULT_ORDER, PARTIES, TIE_ORDERS, Instance, largest_remainder,
                   order_name, profile_name)
from profile_outcomes import ExactTable
from report_utils import DEFAULT_OUT, md_table, pct, write_csv, write_section

DRIVEN = ("constituency", "mixed", "list")
CHANNELS = ("farming-only", "suppression-only", "both", "joint-only")
MOVES = ("add", "withdraw", "move", "larger")
NEW_OUTCOMES = ("all win", "all lose", "mixed", "none")


@lru_cache(maxsize=None)
def lr_seats(T, d, order):
    """Exact largest-remainder list seats (model.py) for a tuple of totals; cached."""
    return tuple(largest_remainder(list(T), d, order))


def channel_label(farm, supp):
    if farm and supp:
        return "both"
    if farm:
        return "farming-only"
    if supp:
        return "suppression-only"
    return "joint-only"


def list_gain_channels(T_old, T_new, p, d, order):
    """Counterfactual list seats of p. T_old, T_new: tuples of 3 total list votes.
    Returns a dict with the counterfactual seats and the channel label."""
    old = lr_seats(tuple(T_old), d, order)[p]
    new = lr_seats(tuple(T_new), d, order)[p]
    own = list(T_old)
    own[p] = T_new[p]                                   # (i) p new, rivals old
    own_cf = lr_seats(tuple(own), d, order)[p]
    riv = list(T_new)
    riv[p] = T_old[p]                                   # (ii) p old, rivals new
    rival_cf = lr_seats(tuple(riv), d, order)[p]
    single = {}
    for q in range(3):                                  # only rival q changes
        if q != p:
            x = list(T_old)
            x[q] = T_new[q]
            single[q] = lr_seats(tuple(x), d, order)[p]
    return {"old": old, "new": new, "own_cf": own_cf, "rival_cf": rival_cf,
            "single_rival_cf": single,
            "label": channel_label(own_cf > old, rival_cf > old),
            "own_full": own_cf >= new, "rival_full": rival_cf >= new,
            "single_rival_gives_gain": any(v > old for v in single.values())}


def deviation_features(E, p, old, new_s):
    """Features of deviations of party p. old = tuple of 3 integer arrays (profile
    coordinates), new_s = integer array of p's new strategies. Returns a dict of arrays
    (one entry per deviation) plus the list-gain channel results."""
    new = list(old)
    new[p] = new_s
    new = tuple(new)
    f = {"dU": E.U[p][new] - E.U[p][old],
         "dcs": E.cs[p][new] - E.cs[p][old],
         "dls": E.ls[p][new] - E.ls[p][old]}
    S_old, S_new = E.member[p][old[p]], E.member[p][new_s]          # (k, d) booleans
    added, removed = S_new & ~S_old, S_old & ~S_new
    n_add, n_rem = added.sum(1), removed.sum(1)
    f["move"] = np.where((n_add == 1) & (n_rem == 0), "add",
                np.where((n_add == 0) & (n_rem == 1), "withdraw",
                np.where((n_add == 1) & (n_rem == 1), "move", "larger")))
    w_old, w_new = E.winners[old], E.winners[new]                    # (k, d)
    n_won = (added & (w_new == p)).sum(1)
    f["new_outcome"] = np.where(n_add == 0, "none",
                       np.where(n_won == n_add, "all win",
                       np.where(n_won == 0, "all lose", "mixed")))
    f["enter_rival_won"] = (added & (w_old >= 0)).any(1)             # p was absent there
    f["enter_unopposed"] = (added & (E.n_running[old] == 1)).any(1)
    f["driven"] = np.where(f["dls"] <= 0, "constituency",
                  np.where(f["dcs"] <= 0, "list", "mixed"))
    f["sacrifice"] = (f["dcs"] < 0) & (f["dls"] > 0)
    rivals = [q for q in range(3) if q != p]
    f["d_loser_rivals"] = sum(E.loser[q][new] - E.loser[q][old] for q in rivals)
    f["d_surplus_rivals"] = sum(E.surplus[q][new] - E.surplus[q][old] for q in rivals)
    f["d_T_rivals"] = sum(E.T[q][new] - E.T[q][old] for q in rivals)
    # channel classification for deviations that gain list seats
    labels = np.full(len(new_s), "", dtype=object)
    extra = [None] * len(new_s)
    T_old = np.stack([E.T[q][old] for q in range(3)], axis=1)
    T_new = np.stack([E.T[q][new] for q in range(3)], axis=1)
    for i in np.nonzero(f["dls"] > 0)[0]:
        ch = list_gain_channels(tuple(int(x) for x in T_old[i]), tuple(int(x) for x in T_new[i]),
                                p, E.inst.d, E.order)
        # consistency with the outcome table (which came from model.outcome)
        assert ch["old"] == E.ls[p][tuple(a[i] for a in old)]
        assert ch["new"] == E.ls[p][tuple(a[i] for a in new)]
        labels[i] = ch["label"]
        extra[i] = ch
    f["channel"] = labels
    f["channel_detail"] = extra
    return f


def all_profitable_deviations(E):
    """Yield (p, features, best_response_flags) for every party."""
    for p in range(3):
        A = np.moveaxis(E.U[p], p, 0)                   # (n_p, rest...)
        rest_shape = A.shape[1:]
        A2 = A.reshape(A.shape[0], -1)                  # (n_p, m)
        gain = A2[None, :, :] - A2[:, None, :]          # gain[s, t, m]: from s to t
        s, t, m = np.nonzero(gain > 0)
        if s.size == 0:
            continue
        rest = np.unravel_index(m, rest_shape)
        coords = list(rest)
        coords.insert(p, s)
        old = tuple(coords)
        best = A2[t, m] == A2.max(axis=0)[m]            # t is a best response at m
        yield p, deviation_features(E, p, old, t), best


def tally(counter, f, mask, prefix):
    """Add the counts of the deviations selected by mask to counter[prefix + key]."""
    counter[prefix + "n"] += int(mask.sum())
    for key in DRIVEN:
        counter[prefix + "driven:" + key] += int((mask & (f["driven"] == key)).sum())
    counter[prefix + "sacrifice"] += int((mask & f["sacrifice"]).sum())
    lg = mask & (f["dls"] > 0)
    counter[prefix + "list_gain"] += int(lg.sum())
    for key in CHANNELS:
        counter[prefix + "channel:" + key] += int((lg & (f["channel"] == key)).sum())
    for i in np.nonzero(lg)[0]:
        ch = f["channel_detail"][i]
        counter[prefix + "own_full"] += int(ch["own_full"])
        counter[prefix + "rival_full"] += int(ch["rival_full"])
        if ch["label"] in ("suppression-only", "both"):
            counter[prefix + "supp:n"] += 1
            counter[prefix + "supp:single_rival"] += int(ch["single_rival_gives_gain"])
            counter[prefix + "supp:dT"] += int(f["d_T_rivals"][i])
            counter[prefix + "supp:dloser"] += int(f["d_loser_rivals"][i])
            counter[prefix + "supp:dsurplus"] += int(f["d_surplus_rivals"][i])
            counter[prefix + "supp:dT<0"] += int(f["d_T_rivals"][i] < 0)
            counter[prefix + "supp:dloser<0"] += int(f["d_loser_rivals"][i] < 0)
            counter[prefix + "supp:dsurplus<0"] += int(f["d_surplus_rivals"][i] < 0)
    for drv in DRIVEN:
        sel = mask & (f["driven"] == drv)
        for key in MOVES:
            counter[prefix + f"{drv}:move:{key}"] += int((sel & (f["move"] == key)).sum())
        for key in NEW_OUTCOMES:
            counter[prefix + f"{drv}:new:{key}"] += int((sel & (f["new_outcome"] == key)).sum())
        counter[prefix + f"{drv}:enter_rival_won"] += int((sel & f["enter_rival_won"]).sum())
        counter[prefix + f"{drv}:enter_unopposed"] += int((sel & f["enter_unopposed"]).sum())


def cycle_features(inst, E, variant):
    """One best-response cycle (witness.py) and the features of each of its moves."""
    game = fast.FastGame(inst)
    U = game.payoff_tables(E.order, (variant,))[variant]
    assert np.array_equal(U, E.U), "fast and exact payoff tables differ"
    steps = witness.improvement_cycle(game, U, "pne")
    if steps is None:
        return None, []
    moves = []
    for prof, p, t in steps:
        old = tuple(np.array([c]) for c in prof)
        f = deviation_features(E, p, old, np.array([t]))
        moves.append((prof, p, t, {k: (v[0] if hasattr(v, "__len__") else v) for k, v in f.items()}))
    return steps, moves


def analyse_counterexample(inst, variant, order):
    E = ExactTable(inst, variant, order)
    c_all, c_br = Counter(), Counter()
    for p, f, best in all_profitable_deviations(E):
        tally(c_all, f, np.ones(len(best), dtype=bool), "")
        tally(c_br, f, best, "")
    steps, moves = cycle_features(inst, E, variant)
    c_cyc = Counter()
    for prof, p, t, f in moves:
        g = {k: np.array([v]) if k != "channel_detail" else [v] for k, v in f.items()}
        tally(c_cyc, g, np.array([True]), "")
    return E, c_all, c_br, c_cyc, steps, moves


# ------------------------------------------------------------------------------------------
# Readable example tables
# ------------------------------------------------------------------------------------------

def fmt3(x):
    return "(" + ", ".join(str(int(v)) for v in x) + ")"


def example_table(name, inst, variant, order=DEFAULT_ORDER):
    E, _, _, _, steps, moves = analyse_counterexample(inst, variant, order)
    lines = [f"### Example `{name}` under {variant} compensation (tie order {order_name(order)})\n",
             "```", inst.describe(), "```\n"]
    if steps is None:
        lines.append("(best-response dynamics reached an equilibrium)")
        return "\n".join(lines)
    header = ["step", "profile", "winners 1..d", "loser comp (a,b,c)", "surplus (a,b,c)",
              "T (a,b,c)", "list seats", "payoffs", "move", "Δcs", "Δls", "driven",
              "channel (own cf / rival cf, list seats before)"]
    rows = []
    for n, (prof, p, t, f) in enumerate(moves):
        P = tuple(set(E.strategies[q][prof[q]]) for q in range(3))
        w = ["-" if x < 0 else PARTIES[x] for x in E.winners[prof]]
        newS = "{" + ",".join(str(j + 1) for j in E.strategies[p][t]) + "}"
        ch = f["channel_detail"]
        chan = "" if ch is None else (f"{ch['label']} ({ch['own_cf']} / {ch['rival_cf']}, "
                                      f"before {ch['old']})")
        rows.append([n + 1, profile_name(P), " ".join(w),
                     fmt3(E.loser[(slice(None),) + prof]), fmt3(E.surplus[(slice(None),) + prof]),
                     fmt3(E.T[(slice(None),) + prof]), fmt3(E.ls[(slice(None),) + prof]),
                     fmt3(E.U[(slice(None),) + prof]),
                     f"{PARTIES[p]} → {newS} ({f['move']})", int(f["dcs"]), int(f["dls"]),
                     f["driven"], chan])
    lines.append(md_table(header, rows))
    lines.append("\nEach row shows the profile BEFORE the move; the next row is the profile "
                 "after it. The last move returns to step 1. 'own cf' / 'rival cf' are p's list "
                 "seats in the farming / suppression counterfactual.\n")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------

def shares_row(label, c):
    n, lg = c["n"], c["list_gain"]
    return [label, f"{n:,}"] + [pct(c["driven:" + k], n) for k in DRIVEN] + \
        [pct(c["sacrifice"], n), f"{lg:,}"] + [pct(c["channel:" + k], lg) for k in CHANNELS]


def instance_weighted(rows, variant, scope):
    sel = [r for r in rows if r["variant"] == variant]
    if not sel:
        return None
    out = Counter()
    for r in sel:
        n, lg = r[f"{scope}_n"], r[f"{scope}_list_gain"]
        for k in DRIVEN:
            out["driven:" + k] += r[f"{scope}_driven:{k}"] / n if n else 0
        out["sacrifice"] += r[f"{scope}_sacrifice"] / n if n else 0
        for k in CHANNELS:
            out["channel:" + k] += r[f"{scope}_channel:{k}"] / lg if lg else 0
        out["lg_instances"] += 1 if lg else 0
    m, mlg = len(sel), max(1, out["lg_instances"])
    return [f"{variant} / {scope} (instance-weighted)", f"{m} inst."] + \
        [f"{100 * out['driven:' + k] / m:.1f}%" for k in DRIVEN] + \
        [f"{100 * out['sacrifice'] / m:.1f}%", f"{out['lg_instances']} inst."] + \
        [f"{100 * out['channel:' + k] / mlg:.1f}%" for k in CHANNELS]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--orders", choices=("default", "all"), default="default")
    args = ap.parse_args()
    orders = [DEFAULT_ORDER] if args.orders == "default" else list(TIE_ORDERS)
    with open(os.path.join(args.out, "task1_counterexamples.json"), encoding="utf-8") as f:
        records = json.load(f)

    agg = defaultdict(Counter)              # (variant, scope) -> counts
    inst_rows, cycle_rows = [], []
    cycles_with = defaultdict(Counter)
    for n, rec in enumerate(records):
        inst, v = Instance.from_dict(rec["instance"]), rec["variant"]
        for order in orders:
            _, c_all, c_br, c_cyc, steps, moves = analyse_counterexample(inst, v, order)
            agg[(v, "all")].update(c_all)
            agg[(v, "best responses")].update(c_br)
            agg[(v, "cycle moves")].update(c_cyc)
            row = {"id": rec["id"], "variant": v, "d": inst.d, "budget_mode": rec["budget_mode"],
                   "order": order_name(order), "cycle_length": len(moves)}
            for scope, c in (("all", c_all), ("br", c_br), ("cycle", c_cyc)):
                for k in ["n", "list_gain", "sacrifice"] + ["driven:" + x for x in DRIVEN] + \
                        ["channel:" + x for x in CHANNELS]:
                    row[f"{scope}_{k}"] = c[k]
            has_list = any(f["driven"] == "list" for *_, f in moves)
            has_gain = any(f["dls"] > 0 for *_, f in moves)
            row["cycle_has_list_driven"] = int(has_list)
            row["cycle_has_list_gain"] = int(has_gain)
            cycles_with[v]["n"] += 1
            cycles_with[v]["list"] += int(has_list)
            cycles_with[v]["gain"] += int(has_gain)
            cycles_with[v]["len"] += len(moves)
            inst_rows.append(row)
            for step, (prof, p, t, f) in enumerate(moves):
                ch = f["channel_detail"]
                cycle_rows.append({
                    "id": rec["id"], "variant": v, "order": order_name(order), "step": step + 1,
                    "mover": PARTIES[p], "move": f["move"], "dcs": int(f["dcs"]),
                    "dls": int(f["dls"]), "driven": f["driven"], "channel": f["channel"],
                    "sacrifice": int(f["sacrifice"]), "new_outcome": f["new_outcome"],
                    "enter_rival_won": int(f["enter_rival_won"]),
                    "enter_unopposed": int(f["enter_unopposed"]),
                    "d_loser_rivals": int(f["d_loser_rivals"]),
                    "d_surplus_rivals": int(f["d_surplus_rivals"]),
                    "own_cf": "" if ch is None else ch["own_cf"],
                    "rival_cf": "" if ch is None else ch["rival_cf"]})
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(records)} counterexamples analysed", flush=True)

    write_csv(os.path.join(args.out, "task3_by_instance.csv"), inst_rows)
    write_csv(os.path.join(args.out, "task3_cycle_moves.csv"), cycle_rows)
    agg_rows = []
    for (v, scope), c in sorted(agg.items()):
        agg_rows.append(dict(variant=v, scope=scope, **c))
    write_csv(os.path.join(args.out, "task3_aggregate.csv"), agg_rows,
              fields=sorted({k for r in agg_rows for k in r}, key=lambda k: (k not in ("variant", "scope"), k)))

    variants = [v for v in ("loser", "full") if any(r["variant"] == v for r in records)]
    header = ["variant / deviations", "N", "constituency-driven", "mixed", "list-driven",
              "sacrifice", "N with Δls>0", "farming-only", "suppression-only", "both",
              "joint-only"]
    rows_a = []
    for v in variants:
        for scope in ("all", "best responses", "cycle moves"):
            rows_a.append(shares_row(f"{v} / {scope}", agg[(v, scope)]))
    for v in variants:
        for scope in ("all", "br"):
            r = instance_weighted(inst_rows, v, scope)
            if r:
                rows_a.append(r)

    rows_b = []
    for v in variants:
        c = cycles_with[v]
        rows_b.append([v, c["n"], f"{c['len'] / max(1, c['n']):.1f}", pct(c["list"], c["n"]),
                       pct(c["gain"], c["n"])])

    rows_c = []
    for v in variants:
        c = agg[(v, "all")]
        for drv in DRIVEN:
            n = c["driven:" + drv]
            if n == 0:
                continue
            rows_c.append([v, drv, f"{n:,}"] + [pct(c[f"{drv}:move:{k}"], n) for k in MOVES] +
                          [pct(c[f"{drv}:new:{k}"], n) for k in NEW_OUTCOMES] +
                          [pct(c[f"{drv}:enter_rival_won"], n), pct(c[f"{drv}:enter_unopposed"], n)])

    rows_d = []
    for v in variants:
        for scope in ("all", "cycle moves"):
            c = agg[(v, scope)]
            k = c["supp:n"]
            rows_d.append([v, scope, k,
                           "n/a" if not k else f"{c['supp:dT'] / k:+.2f}",
                           "n/a" if not k else f"{c['supp:dloser'] / k:+.2f}",
                           "n/a" if not k else f"{c['supp:dsurplus'] / k:+.2f}",
                           pct(c["supp:dT<0"], k), pct(c["supp:dloser<0"], k),
                           pct(c["supp:dsurplus<0"], k), pct(c["supp:single_rival"], k)])
    full_gain = []
    for v in variants:
        c = agg[(v, "all")]
        full_gain.append([v, pct(c["own_full"], c["list_gain"]), pct(c["rival_full"], c["list_gain"])])

    n_records = Counter(r["variant"] for r in records)
    text = [
        "## Task 3: channel decomposition of profitable deviations\n",
        f"{len(records)} distinct counterexamples from Task 1 "
        f"({', '.join(f'{v}: {n_records[v]}' for v in variants)}), "
        f"tie order(s): {', '.join(order_name(o) for o in orders)}. Every strictly profitable "
        "unilateral deviation from every profile is counted once ('all'); 'best responses' keeps "
        "only deviations to a payoff-maximising strategy; 'cycle moves' are the moves of one "
        "best-response cycle per counterexample. Driven: constituency if Δls ≤ 0, list if "
        "Δcs ≤ 0 (includes sacrifices, Δcs < 0 and Δls > 0), mixed if both > 0. The channel "
        "columns are shares of the deviations with Δls > 0. Farming = p's new total with the "
        "rivals' old totals gives p a list seat more; suppression = p's old total with the "
        "rivals' new totals does. Instance-weighted rows average the shares per counterexample.\n",
        md_table(header, rows_a),
        "\n**Cycles.** Every counterexample has a best-response cycle (no PNE).\n",
        md_table(["variant", "cycles", "mean length", "with ≥1 list-driven move",
                  "with ≥1 move gaining list seats"], rows_b),
        "\n**What the moves look like** (all profitable deviations, by driver).\n",
        md_table(["variant", "driven", "N"] + [f"move: {k}" for k in MOVES] +
                 [f"new cand.: {k}" for k in NEW_OUTCOMES] +
                 ["enters rival-won", "enters rival-unopposed"], rows_c),
        "\n**Suppression decomposed.** Deviations whose list gain involves the rival channel "
        "(suppression-only or both): mean change of the two rivals' total list votes, split "
        "into loser-compensation and winner-surplus parts, and whether a single rival's change "
        "already gives the gain.\n",
        md_table(["variant", "deviations", "N", "mean ΔT rivals", "mean Δloser rivals",
                  "mean Δsurplus rivals", "ΔT rivals < 0", "Δloser < 0", "Δsurplus < 0",
                  "one rival suffices"], rows_d),
        "\nShare of list gains that one channel reproduces COMPLETELY (all deviations):\n",
        md_table(["variant", "own channel alone gives full Δls", "rival channel alone gives full Δls"],
                 full_gain),
        "\n### Hand-checkable examples\n",
        example_table("loser7", known_instance("loser7"), "loser"),
        example_table("full14_equal", known_instance("full14_equal"), "full"),
    ]
    write_section(args.out, "summary_task3.md", "\n".join(text))
    print("\n".join(text))

    import plots_channels
    print("plot:", plots_channels.channel_plot(agg, variants, args.out))


if __name__ == "__main__":
    main()
