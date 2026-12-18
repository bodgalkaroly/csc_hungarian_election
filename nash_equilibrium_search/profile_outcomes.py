"""
profile_outcomes.py -- the complete outcome of EVERY strategy profile, computed with the
exact reference rules of model.py (Fractions in the largest-remainder step).

Used by Task 3 (channel decomposition) and by the scaling spot checks. Strategies are
numbered exactly as in strategies.py / fast_checker.py, so array positions agree with the
fast checker's payoff table U[p, s_a, s_b, s_c] (this is checked in the tests).

ExactTable fields (n = (n_a, n_b, n_c) strategy counts, d constituencies):
  strategies     list of 3 lists of tuples (the strategies of a, b, c)
  member[p]      bool array (n_p, d): does strategy s of party p run in constituency j
  winners        int8 (n_a, n_b, n_c, d): winning party per constituency, -1 = empty seat
  n_running      int8 (n_a, n_b, n_c, d): number of candidates per constituency
  cs             (3, n_a, n_b, n_c): constituency seats of each party
  loser          (3, ...): loser compensation votes (0 under variant 'none')
  surplus        (3, ...): winner-surplus compensation votes (non-zero only under 'full')
  T              (3, ...): total list votes  T_p = V_p + loser_p + surplus_p
  ls             (3, ...): list seats (largest remainder, exact)
  U              (3, ...): payoffs = cs + ls
"""

import numpy as np

from model import (DEFAULT_ORDER, constituency_compensation, outcome, plurality_winner,
                   sincere_votes)
from strategies import enumerate_strategies, membership_matrix


class ExactTable:
    def __init__(self, inst, variant, order=DEFAULT_ORDER):
        self.inst, self.variant, self.order = inst, variant, order
        d = inst.d
        self.strategies = [enumerate_strategies(d, k) for k in inst.budgets]
        self.member = [membership_matrix(s, d) for s in self.strategies]
        n = tuple(len(s) for s in self.strategies)
        self.n = n
        self.winners = np.full(n + (d,), -1, dtype=np.int8)
        self.n_running = np.zeros(n + (d,), dtype=np.int8)
        for name in ("cs", "loser", "surplus", "T", "ls", "U"):
            setattr(self, name, np.zeros((3,) + n, dtype=np.int64))

        # Compensation split per constituency depends only on the set of running parties;
        # cache it (computed with model.py's reference functions).
        split_cache = {}

        def split(j, running):
            key = (j, running)
            if key not in split_cache:
                votes = sincere_votes(inst.counts[j], running)
                w = plurality_winner(votes, running, order)
                lose = (constituency_compensation(votes, running, w, "loser")
                        if variant in ("loser", "full") else [0, 0, 0])
                full = (constituency_compensation(votes, running, w, "full")
                        if variant == "full" else lose)
                split_cache[key] = (lose, [f - l for f, l in zip(full, lose)])
            return split_cache[key]

        for idx in np.ndindex(*n):
            profile = tuple(set(self.strategies[p][idx[p]]) for p in range(3))
            o = outcome(inst, profile, variant, order)            # the reference outcome
            self.winners[idx] = [-1 if w is None else w for w in o["winners"]]
            lose_tot, surp_tot = [0, 0, 0], [0, 0, 0]
            for j in range(d):
                running = frozenset(p for p in range(3) if j in profile[p])
                self.n_running[idx + (j,)] = len(running)
                lose, surp = split(j, running)
                lose_tot = [a + b for a, b in zip(lose_tot, lose)]
                surp_tot = [a + b for a, b in zip(surp_tot, surp)]
            # the split must add up to model.py's compensation votes
            assert [a + b for a, b in zip(lose_tot, surp_tot)] == o["compensation"]
            for p in range(3):
                at = (p,) + idx
                self.cs[at] = o["constituency_seats"][p]
                self.loser[at] = lose_tot[p]
                self.surplus[at] = surp_tot[p]
                self.T[at] = o["total_list_votes"][p]
                self.ls[at] = o["list_seats"][p]
                self.U[at] = o["payoffs"][p]
