"""
strategies.py -- strategy spaces for the fast checker.

A party with budget k in a game with d constituencies may run in any set S of
constituencies with |S| <= k (the empty set included: unused tokens are allowed).
The number of strategies is sum_{i=0..k} C(d, i); for d = 7 and k = 6 that is 127.
"""

from itertools import combinations

import numpy as np


def enumerate_strategies(d, k):
    """All feasible strategies as sorted tuples, ordered by size then lexicographically.
    Index 0 is always the empty strategy ()."""
    return [c for size in range(k + 1) for c in combinations(range(d), size)]


def membership_matrix(strategies, d):
    """M[s, j] = True iff strategy s runs a candidate in constituency j."""
    M = np.zeros((len(strategies), d), dtype=bool)
    for s, S in enumerate(strategies):
        M[s, list(S)] = True
    return M


def neighbour_table(strategies, d):
    """One-candidate deviations. For every strategy S, the indices of all feasible T that
    arise from S by adding one candidate, withdrawing one, or moving one to another
    constituency. Rows are padded with S's own index (harmless when taking a maximum)."""
    index = {frozenset(S): s for s, S in enumerate(strategies)}  # only feasible strategies
    rows = []
    for s, S in enumerate(strategies):
        S = frozenset(S)
        outside = [j for j in range(d) if j not in S]
        cands = set()
        for j in S:                                   # withdraw j
            cands.add(S - {j})
        for j in outside:                             # add j (if the budget allows)
            cands.add(S | {j})
        for j in S:                                   # move a candidate from j to i
            for i in outside:
                cands.add((S - {j}) | {i})
        rows.append(sorted(index[T] for T in cands if T in index))
    width = max(1, max(len(r) for r in rows))
    table = np.empty((len(strategies), width), dtype=np.intp)
    for s, r in enumerate(rows):
        table[s] = r + [s] * (width - len(r))
    return table
