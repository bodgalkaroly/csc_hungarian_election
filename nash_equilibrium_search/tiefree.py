"""
tiefree.py -- random TIE-FREE single-peaked instances (used by Tasks 1 and 4).

Generation of one candidate instance (with random stream rng):
  1. axis: uniformly one of the 3 axes;
  2. vmax: uniformly one of VMAX_CHOICES = (2, 4, 6, 9), once per instance;
  3. budgets:
       'random' mode: k_p uniform in {1, ..., d-1}, independently per party;
       'equal'  mode: one k uniform in {1, ..., d-1}, and k_a = k_b = k_c = k;
  4. voters: in every constituency, the number of voters with each of the 4 allowed
     (single-peaked) rankings is uniform in {0, ..., vmax}; a constituency in which all
     four counts are 0 is redrawn, so no constituency is empty.
The candidate is kept only if it is TIE-FREE: in every constituency and for every set
of at least two running parties, the plurality winner is unique. Otherwise the whole
instance (steps 1-4) is redrawn. Ties in the LIST tier (equal largest remainders) are
not excluded, so tie orders can still matter there.

Instance number i of configuration (d, budget mode) under master seed `seed` uses its own
stream numpy.random.default_rng([seed, d, mode_index, i]), so it can be regenerated alone.
"""

import numpy as np

from model import AXES, Instance, allowed_rankings, sincere_votes

VMAX_CHOICES = (2, 4, 6, 9)
BUDGET_MODES = ("random", "equal")


def is_tie_free(inst):
    """True iff in every constituency every running set with >= 2 parties has a unique
    plurality winner."""
    for counts_j in inst.counts:
        for R in range(1, 8):
            running = {p for p in range(3) if (R >> p) & 1}
            if len(running) < 2:
                continue
            votes = sincere_votes(counts_j, running)
            top = max(votes[p] for p in running)
            if sum(1 for p in running if votes[p] == top) > 1:
                return False
    return True


def draw_candidate(rng, d, budget_mode):
    """One candidate instance (not yet filtered). Returns (instance, vmax)."""
    axis = AXES[rng.integers(3)]
    vmax = int(rng.choice(VMAX_CHOICES))
    if budget_mode == "random":
        budgets = tuple(int(k) for k in rng.integers(1, d, size=3))
    elif budget_mode == "equal":
        k = int(rng.integers(1, d))
        budgets = (k, k, k)
    else:
        raise ValueError(budget_mode)
    allowed = allowed_rankings(axis)
    counts = []
    for _ in range(d):
        while True:                                   # redraw empty constituencies
            c = rng.integers(0, vmax + 1, size=4)
            if c.sum() > 0:
                break
        row = [0] * 6
        for r, x in zip(allowed, c):
            row[r] = int(x)
        counts.append(row)
    return Instance(d, axis, budgets, counts), vmax


def generate_tiefree(seed, d, i, budget_mode):
    """Instance number i of configuration (d, budget_mode). Returns
    (instance, vmax, number of candidates drawn until a tie-free one was found)."""
    rng = np.random.default_rng([seed, d, BUDGET_MODES.index(budget_mode), i])
    draws = 0
    while True:
        draws += 1
        inst, vmax = draw_candidate(rng, d, budget_mode)
        if is_tie_free(inst):
            inst.check()
            return inst, vmax, draws


def canonical_key(inst):
    """Identifies an instance up to the order of its constituencies (which does not
    change the game). Used to remove duplicate counterexamples."""
    return (inst.d, inst.axis, tuple(inst.budgets),
            tuple(sorted(tuple(row) for row in inst.counts)))
