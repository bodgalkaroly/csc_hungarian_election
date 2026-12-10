"""
simple_checker.py -- slow, loop-based checker used to validate the fast one.

It follows the definitions literally:
  * strategies are Python frozensets of constituencies, enumerated with itertools;
  * the payoff of every profile is computed from the raw voter counts with the reference
    rules in model.py (sincere voting, plurality, compensation, largest remainder with
    exact fractions);
  * a profile is a PNE if no party has ANY feasible strategy with a strictly higher payoff;
  * it is a one-candidate-deviation equilibrium if no party gains by a strategy T that
    differs from its current S by adding, withdrawing or moving one candidate, which is
    checked directly through the symmetric difference of S and T.
Nothing here is shared with fast_checker.py.
"""

from itertools import combinations, product

from model import DEFAULT_ORDER, payoffs


def all_strategies(d, k):
    return [frozenset(c) for size in range(k + 1) for c in combinations(range(d), size)]


def is_one_candidate_change(S, T):
    """Add or withdraw one candidate (|S xor T| = 1), or move one (|S xor T| = 2, same size)."""
    diff = S ^ T
    return len(diff) == 1 or (len(diff) == 2 and len(S) == len(T))


def payoff_table(inst, variant, order=DEFAULT_ORDER):
    """dict: profile (S_a, S_b, S_c) -> payoff tuple."""
    strats = [all_strategies(inst.d, k) for k in inst.budgets]
    return strats, {prof: payoffs(inst, prof, variant, order) for prof in product(*strats)}


def equilibria(inst, variant, order=DEFAULT_ORDER):
    """Return (payoff table, set of PNE profiles, set of 1-dev equilibrium profiles)."""
    strats, U = payoff_table(inst, variant, order)
    pne, dev1 = set(), set()
    for prof, u in U.items():
        is_pne, is_dev1 = True, True
        for p in range(3):
            for T in strats[p]:
                alt = list(prof)
                alt[p] = T
                if U[tuple(alt)][p] > u[p]:            # strictly better deviation exists
                    is_pne = False
                    if is_one_candidate_change(prof[p], T):
                        is_dev1 = False
        if is_pne:
            pne.add(prof)
        if is_dev1:
            dev1.add(prof)
    return U, pne, dev1
