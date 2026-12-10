"""
witness.py -- evidence for counterexamples, so they can be checked by hand.

  * improvement_cycle: start from the profile where nobody runs and let parties, in
    round-robin order, switch to a best response (or, for the one-candidate notion, to the
    best one-candidate change) whenever that strictly improves their payoff. In a finite
    game without equilibrium this must eventually revisit a profile; the part between the
    two visits is a cycle of strict improvements.
    NOTE: a cycle illustrates instability but is not by itself a proof that NO equilibrium
    exists. The proof is the certificate below.
  * certificate: for EVERY profile, one party with a strictly profitable deviation. If
    every line checks out, no profile is an equilibrium.
  * verify_with_reference: recompute the equilibria with the simple loop-based checker
    (all 6 tie-breaking orders), when the game is small enough.
  * shrink: greedily make a counterexample smaller (drop a constituency, remove a voter,
    lower a budget) while it stays a counterexample.
"""

import numpy as np

import fast_checker as fast
import simple_checker as simple
from model import (DEFAULT_ORDER, PARTIES, TIE_ORDERS, Instance, order_name, outcome, payoffs,
                   profile_name)


def _strategy_sets(game):
    return [[frozenset(S) for S in strats] for strats in game.strategies]


def _alternatives(game, p, s, notion):
    """Strategy indices party p may switch to from strategy index s."""
    if notion == "pne":
        return np.arange(game.n[p])
    return np.unique(game.nbr[p][s])


def improvement_cycle(game, U, notion="pne", start=(0, 0, 0), max_steps=100000):
    """Return the list of steps of a strict-improvement cycle, or None if the dynamics
    reach an equilibrium. Each step is (profile_idx, mover, new_strategy_idx)."""
    prof = tuple(start)
    seen = {prof: 0}
    steps = []
    last = 2
    for _ in range(max_steps):
        move = None
        for offset in range(1, 4):                      # round-robin after the last mover
            p = (last + offset) % 3
            current = int(U[(p,) + prof])
            alts = _alternatives(game, p, prof[p], notion)
            idx = list(prof)
            vals = []
            for t in alts:
                idx[p] = t
                vals.append(int(U[(p,) + tuple(idx)]))
            best = int(alts[int(np.argmax(vals))])       # first best alternative
            if max(vals) > current:
                move = (p, best)
                break
        if move is None:
            return None                                  # reached an equilibrium
        p, best = move
        steps.append((prof, p, best))
        new = list(prof)
        new[p] = best
        prof = tuple(new)
        last = p
        if prof in seen:
            return steps[seen[prof]:]
        seen[prof] = len(steps)
    raise RuntimeError("no cycle found within max_steps")


def describe_cycle(inst, game, steps, variant, order=DEFAULT_ORDER):
    """Readable description of a cycle, with full outcome details for each profile.
    Every payoff printed is recomputed with the reference rules in model.py."""
    sets = _strategy_sets(game)
    lines = []
    for n, (prof, p, best) in enumerate(steps):
        P = tuple(sets[q][prof[q]] for q in range(3))
        o = outcome(inst, P, variant, order)
        new = list(P)
        new[p] = sets[p][best]
        new_pay = payoffs(inst, tuple(new), variant, order)
        win = ["-" if w is None else PARTIES[w] for w in o["winners"]]
        lines.append(f"  step {n + 1}: {profile_name(P)}")
        lines.append(f"      constituency winners {' '.join(win)}  | seats "
                     f"{o['constituency_seats']}  comp {o['compensation']}  "
                     f"T {o['total_list_votes']}  list seats {o['list_seats']}  "
                     f"=> payoffs {o['payoffs']}")
        lines.append(f"      {PARTIES[p]} deviates to {{"
                     f"{','.join(str(j + 1) for j in sorted(sets[p][best]))}}}: "
                     f"{o['payoffs'][p]} -> {new_pay[p]}  (payoffs become {new_pay})")
        assert new_pay[p] > o["payoffs"][p], "cycle step is not an improvement"
    return "\n".join(lines)


def certificate(game, U, notion="pne"):
    """For every profile, one party with a strictly profitable deviation (the first party
    a, b, c that has one, and its best such deviation). Returns a list of
    (profile_idx, payoffs, party, new_strategy_idx, new_payoff), or raises if some
    profile has no profitable deviation (i.e. it is an equilibrium)."""
    rows = []
    for prof in np.ndindex(*game.n):
        u = tuple(int(U[(q,) + prof]) for q in range(3))
        for p in range(3):
            alts = _alternatives(game, p, prof[p], notion)
            idx = list(prof)
            best_t, best_v = None, u[p]
            for t in alts:
                idx[p] = t
                v = int(U[(p,) + tuple(idx)])
                if v > best_v:
                    best_t, best_v = int(t), v
            if best_t is not None:
                rows.append((prof, u, p, best_t, best_v))
                break
        else:
            raise ValueError(f"profile {prof} is an equilibrium")
    return rows


def write_certificate(path, inst, game, rows, variant, order, notion):
    sets = _strategy_sets(game)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Certificate that no {notion} equilibrium exists; variant {variant}, "
                f"tie order {order_name(order)}\n")
        f.write("# Instance:\n# " + inst.describe().replace("\n", "\n# ") + "\n")
        f.write("# profile ; payoffs ; deviating party ; new strategy ; new payoff of that party\n")
        for prof, u, p, t, v in rows:
            P = tuple(sets[q][prof[q]] for q in range(3))
            f.write(f"{profile_name(P)} ; {u} ; {PARTIES[p]} ; "
                    f"{{{','.join(str(j + 1) for j in sorted(sets[p][t]))}}} ; {u[p]} -> {v}\n")


def verify_with_reference(inst, variant, notion="pne", max_profiles=40000):
    """Re-check with the simple checker under all 6 orders. Returns a dict
    order -> number of equilibria, or None if the game is too large."""
    n = 1
    for k in inst.budgets:
        n *= len(simple.all_strategies(inst.d, k))
    if n > max_profiles:
        return None
    out = {}
    for order in TIE_ORDERS:
        _, pne, dev1 = simple.equilibria(inst, variant, order)
        out[order] = len(pne) if notion == "pne" else len(dev1)
    return out


def no_equilibrium_in_any_order(inst, variant, notion="pne"):
    """True iff the instance has no equilibrium of the given notion under ALL 6 orders.
    Stops at the first order that has one."""
    game = fast.FastGame(inst)
    for order in TIE_ORDERS:
        U = game.payoff_tables(order, (variant,))[variant]
        mask = fast.pne_mask(U) if notion == "pne" else fast.one_dev_mask(U, game.nbr)
        if mask.any():
            return False
    return True


def _candidates(inst):
    """Smaller instances, most reducing first: drop a constituency, remove a voter,
    lower a budget. The model's constraints (d >= 3, 1 <= k <= d-1, >= 1 voter per
    constituency) are respected."""
    d = inst.d
    if d > 3:
        for j in range(d):
            counts = [list(r) for i, r in enumerate(inst.counts) if i != j]
            budgets = tuple(min(k, d - 2) for k in inst.budgets)
            yield Instance(d - 1, inst.axis, budgets, counts)
    for j in range(d):
        if sum(inst.counts[j]) > 1:
            for r in range(6):
                if inst.counts[j][r] > 0:
                    counts = [list(x) for x in inst.counts]
                    counts[j][r] -= 1
                    yield Instance(d, inst.axis, inst.budgets, counts)
    for p in range(3):
        if inst.budgets[p] > 1:
            budgets = list(inst.budgets)
            budgets[p] -= 1
            yield Instance(d, inst.axis, tuple(budgets), [list(x) for x in inst.counts])


def shrink(inst, variant, notion="pne", log=print):
    """Greedy local minimisation of a counterexample."""
    assert no_equilibrium_in_any_order(inst, variant, notion)
    improved = True
    while improved:
        improved = False
        for cand in _candidates(inst):
            if no_equilibrium_in_any_order(cand, variant, notion):
                inst = cand
                improved = True
                log(f"    shrunk to d={inst.d}, {inst.total_voters()} voters, "
                    f"budgets {inst.budgets}")
                break
    return inst


def full_report(inst, variant, notion="pne", order=DEFAULT_ORDER, certificate_path=None):
    """Readable report: the instance, a strict-improvement cycle with outcome details,
    the reference re-check, and (optionally) a certificate file."""
    game = fast.FastGame(inst)
    U = game.payoff_tables(order, (variant,))[variant]
    lines = [inst.describe(),
             f"  variant: {variant}; notion: "
             f"{'pure Nash equilibrium' if notion == 'pne' else 'one-candidate-deviation equilibrium'}"]
    steps = improvement_cycle(game, U, notion)
    if steps is None:
        lines.append(f"  (improvement dynamics reached an equilibrium under {order_name(order)})")
    else:
        lines.append(f"  Improvement cycle of length {len(steps)} under tie order "
                     f"{order_name(order)}:")
        lines.append(describe_cycle(inst, game, steps, variant, order))
    ref = verify_with_reference(inst, variant, notion)
    if ref is None:
        lines.append("  (too large for the simple reference checker)")
    else:
        lines.append("  Reference checker, number of equilibria per tie order: "
                     + ", ".join(f"{order_name(o)}: {c}" for o, c in ref.items()))
    if certificate_path is not None and int(np.prod(game.n)) <= 50000:
        try:
            rows = certificate(game, U, notion)
            write_certificate(certificate_path, inst, game, rows, variant, order, notion)
            lines.append(f"  Certificate ({len(rows)} profiles) written to {certificate_path}")
        except ValueError as e:
            lines.append(f"  No certificate: {e}")
    return "\n".join(lines)
