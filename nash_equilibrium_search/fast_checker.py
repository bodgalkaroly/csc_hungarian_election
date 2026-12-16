"""
fast_checker.py -- exact brute force over all strategy profiles with numpy.

Method (no Python loop over profiles; all arithmetic is integer, hence exact)
---------------------------------------------------------------------------
1. Strategies of party p are numbered 0 .. n_p - 1 (see strategies.py). A profile is a
   triple of indices (s_a, s_b, s_c); every array below that depends on the profile has
   shape (n_a, n_b, n_c), one entry per profile.

2. Per constituency j, only the SET of running parties matters. We encode it as
   R = 1*[a runs] + 2*[b runs] + 4*[c runs]  in {0, ..., 7}
   and precompute, for each j and each of the 8 values of R, a small table with the
   constituency seat of each party and its compensation votes (loser and full variants).

3. Seats and compensation votes are sums over constituencies of table entries
   f_j(R_j). Write a_j, b_j, c_j in {0,1} for "a / b / c runs in j" under the profile.
   Splitting on c_j,
        f_j(a_j, b_j, c_j) = h_j(a_j, b_j) + c_j * D_j(a_j, b_j),
   with h_j = f_j(., ., 0) and D_j = f_j(., ., 1) - f_j(., ., 0). Summing over j:
        sum_j f_j = H[s_a, s_b] + sum_j D_j[s_a, s_b] * c_j[s_c],
   and the last term is a matrix product (n_a*n_b x d) times (d x n_c). The entries are
   small integers, and a float64 matrix product of integers is exact as long as all sums
   stay below 2^53 (here they are below a few thousand), so this is exact and fast.

4. List seats by largest remainder, with integers only. With S = sum_q T_q, party p gets
   q_p = (d * T_p) // S seats, and its remainder is r_p = (d * T_p) % S (all remainders
   have the same denominator S, so comparing the integers r_p is exact). The leftover seats
   d - sum q_p go to the parties ranked highest by (r_p descending, tie-break priority).

5. Payoff table U[p, s_a, s_b, s_c] = constituency seats + list seats.
   PNE:    U[a] equals its maximum along axis 0 (a's own strategies), and similarly for b
           along axis 1 and c along axis 2.
   1-dev:  same, but the maximum is taken only over the one-candidate neighbours of the
           current strategy (adding / withdrawing / moving one candidate).
"""

import numpy as np

from model import DEFAULT_ORDER, RANKINGS, TIE_ORDERS, VARIANTS  # data format only
from strategies import enumerate_strategies, membership_matrix, neighbour_table

# RUN[R, p] = True iff party p runs when the running set has code R.
RUN = np.array([[(R >> p) & 1 for p in range(3)] for R in range(8)], dtype=bool)


def _top_running_onehot():
    """TOP[r, R, p] = 1 iff party p is the highest-ranked running party for ranking r
    when the running set has code R (all zeros when R = 0, nobody runs)."""
    TOP = np.zeros((6, 8, 3), dtype=np.int64)
    for r, ranking in enumerate(RANKINGS):
        for R in range(1, 8):
            first = next(p for p in ranking if RUN[R, p])
            TOP[r, R, first] = 1
    return TOP


TOP = _top_running_onehot()


def constituency_tables(counts, order):
    """For every constituency j and running-set code R (shape (d, 8, ...)):
         votes[j, R, p]  sincere votes of p
         seat[j, R, p]   1 iff p wins the seat
         loser[j, R, p]  p's compensation votes in the 'loser' variant
         full[j, R, p]   p's compensation votes in the 'full' variant
    """
    counts = np.asarray(counts, dtype=np.int64)                 # (d, 6)
    votes = np.einsum("jr,rRp->jRp", counts, TOP)               # (d, 8, 3)
    # Priority: the party first in `order` gets the highest number (2), the last gets 0.
    prio = np.zeros(3, dtype=np.int64)
    for i, p in enumerate(order):
        prio[p] = 2 - i
    # Winner = running party with the largest (votes, priority); 4*votes + prio encodes this
    # lexicographic comparison exactly because prio < 4. Non-running parties get -1.
    key = np.where(RUN[None, :, :], 4 * votes + prio[None, None, :], -1)
    winner = key.argmax(axis=2)                                 # (d, 8)
    seat = (winner[:, :, None] == np.arange(3)[None, None, :]) & RUN[None, :, :]
    seat = seat.astype(np.int64)                                # R = 0: nobody wins
    running_loser = RUN[None, :, :] & (seat == 0)
    loser = np.where(running_loser, votes, 0)
    # Runner-up votes = largest vote count among running non-winners (0 if unopposed).
    runner_up = loser.max(axis=2)                               # (d, 8)
    winner_votes = (votes * seat).sum(axis=2)
    surplus = np.maximum(0, winner_votes - runner_up - 1)       # 0 when R = 0
    full = loser + seat * surplus[:, :, None]
    return votes, seat, loser, full


def largest_remainder_vec(T, seats, order):
    """Vectorised largest remainder. T has shape (3, ...) (integers); returns the same shape."""
    # int32 is exact here: seats * sum(T) is a few thousand at most (checked below).
    T = T.astype(np.int32)
    S = T[0] + T[1] + T[2]
    assert int(S.max()) * seats < 2 ** 31
    num = T * np.int32(seats)
    q = num // S                                     # floor of the Hare quotas
    r = num - q * S                                  # remainders, all over the same S
    leftover = np.int32(seats) - (q[0] + q[1] + q[2])
    pos = {p: i for i, p in enumerate(order)}        # smaller = higher priority
    out = q
    for p in range(3):
        # rank of p = number of parties that come before p in the remainder ranking:
        # o comes before p if its remainder is larger, or equal with higher priority.
        rank = np.zeros(S.shape, dtype=np.int8)
        for o in range(3):
            if o != p:
                rank += (r[o] >= r[p]) if pos[o] < pos[p] else (r[o] > r[p])
        out[p] += rank < leftover                    # the top `leftover` parties get +1
    return out


class FastGame:
    """All order- and variant-independent precomputation for one instance."""

    def __init__(self, inst):
        self.inst = inst
        self.d = inst.d
        self.strategies = [enumerate_strategies(inst.d, k) for k in inst.budgets]
        self.n = tuple(len(s) for s in self.strategies)
        M = [membership_matrix(s, inst.d) for s in self.strategies]   # (n_p, d)
        # AB[s_a, s_b, j] = a_j + 2 b_j  (the running-set code in j, ignoring c), in {0..3}
        self.AB = (M[0][:, None, :].astype(np.intp) + 2 * M[1][None, :, :].astype(np.intp))
        # Cmat[j, s_c] = 1.0 iff c runs in j under strategy s_c (float for the matrix product)
        self.Cmat = M[2].T.astype(np.float64)
        self.V = np.array(inst.list_votes(), dtype=np.int64)
        self.nbr = [neighbour_table(s, inst.d) for s in self.strategies]

    def payoff_tables(self, order=DEFAULT_ORDER, variants=VARIANTS):
        """Return {variant: U} with U of shape (3, n_a, n_b, n_c), dtype int8."""
        _, seat, loser, full = constituency_tables(self.inst.counts, order)
        # One combined lookup table per constituency: columns 0-2 seats, 3-5 loser comp,
        # 6-8 full comp.
        table = np.concatenate([seat, loser, full], axis=2)        # (d, 8, 9)
        n_a, n_b, n_c = self.n
        H = np.zeros((n_a, n_b, 9), dtype=np.int64)
        D = np.zeros((n_a, n_b, self.d, 9), dtype=np.int64)
        for j in range(self.d):                                    # loop over constituencies
            h = table[j, 0:4]                # codes 0..3: c does not run
            g = table[j, 4:8]                # codes 4..7: c runs
            H += h[self.AB[:, :, j]]
            D[:, :, j, :] = (g - h)[self.AB[:, :, j]]
        # acc[col, s_a, s_b, s_c] = H[s_a, s_b, col] + sum_j D[s_a, s_b, j, col] * c_j[s_c]
        assert np.abs(D).sum() < 2 ** 50, "float64 product would not be exact"
        acc = np.empty((9, n_a, n_b, n_c), dtype=np.int32)
        for col in range(9):
            prod = D[:, :, :, col].reshape(n_a * n_b, self.d).astype(np.float64) @ self.Cmat
            acc[col] = prod.reshape(n_a, n_b, n_c).astype(np.int32) + H[:, :, col, None]
        seats = acc[0:3]
        comp = {"none": np.zeros_like(seats), "loser": acc[3:6], "full": acc[6:9]}
        out = {}
        for v in variants:
            T = self.V[:, None, None, None] + comp[v]
            list_seats = largest_remainder_vec(T, self.d, order)
            out[v] = (seats + list_seats).astype(np.int8)
        return out


def pne_mask(U):
    """Boolean array over profiles: True where no party has a profitable deviation."""
    return (
        (U[0] == U[0].max(axis=0, keepdims=True))
        & (U[1] == U[1].max(axis=1, keepdims=True))
        & (U[2] == U[2].max(axis=2, keepdims=True))
    )


def one_dev_mask(U, nbr):
    """True where no party gains by adding, withdrawing or moving a single candidate."""
    mask = np.ones(U.shape[1:], dtype=bool)
    for p in range(3):
        best = U[p]
        for m in range(nbr[p].shape[1]):            # loop over neighbour slots, not profiles
            best = np.maximum(best, np.take(U[p], nbr[p][:, m], axis=p))
        mask &= U[p] >= best
    return mask


def distinct_outcomes(U, mask):
    """Number of distinct payoff vectors among the profiles in `mask`."""
    if not mask.any():
        return 0
    code = (U[0][mask].astype(np.int64) * 64 + U[1][mask]) * 64 + U[2][mask]
    return int(np.unique(code).size)


def analyse(inst, variants=VARIANTS, orders=TIE_ORDERS, keep_tables=False):
    """Full analysis of one instance.

    Returns {variant: {order: {...}}} where each inner dict holds
      n_pne, n_dev1           number of PNE / one-candidate-deviation equilibria (profiles)
      out_pne, out_dev1       number of distinct payoff vectors among them
      (and, if keep_tables, U and the two masks)
    """
    game = FastGame(inst)
    res = {v: {} for v in variants}
    for order in orders:
        tables = game.payoff_tables(order, variants)
        for v in variants:
            U = tables[v]
            pm = pne_mask(U)
            dm = one_dev_mask(U, game.nbr)
            entry = {
                "n_pne": int(pm.sum()),
                "n_dev1": int(dm.sum()),
                "out_pne": distinct_outcomes(U, pm),
                "out_dev1": distinct_outcomes(U, dm),
            }
            if keep_tables:
                entry.update(U=U, pne=pm, dev1=dm)
            res[v][order] = entry
    return game, res


def status(counts):
    """'all' / 'some' / 'none': in how many tie-breaking orders an equilibrium exists."""
    k = sum(1 for c in counts if c > 0)
    return "all" if k == len(counts) else ("none" if k == 0 else "some")
