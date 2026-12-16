"""
generate.py -- reproducible random instances (and exhaustive enumeration of tiny ones).

Random instances
----------------
Instance number i with d constituencies under master seed `seed` is generated from its own
random stream numpy.random.default_rng([seed, d, i]). So every instance can be regenerated
on its own, independently of how many other instances were generated before it.

  * axis: uniformly one of the 3 axes (i.e. which party is in the middle);
  * budgets: k_p uniform in {1, ..., d-1}, independently for the three parties;
  * voters: each constituency gets a uniform number of voters in {vmin, ..., vmax};
  * rankings:
      - 'uniform':   every voter independently picks one of the 4 single-peaked
                     rankings with probability 1/4;
      - 'dirichlet': each constituency first draws its own ranking shares from a
                     Dirichlet(alpha, alpha, alpha, alpha) distribution, then its voters
                     pick rankings with those probabilities. Small alpha (< 1) gives very
                     lopsided constituencies, large alpha approaches 'uniform'.

Exhaustive enumeration
----------------------
`exhaustive_instances` lists every instance with d constituencies and 1..max_voters voters
per constituency, for all budget vectors. It fixes the axis to a-b-c and treats
constituencies as unordered (a multiset): relabelling constituencies or parties does not
change whether an instance has a PNE under *some* / *all* of the 6 tie-breaking orders.
(Counts under ONE fixed order are not invariant under relabelling parties.)
"""

from itertools import combinations_with_replacement, product

import numpy as np

from model import AXES, Instance, allowed_rankings


def instance_rng(seed, d, i):
    return np.random.default_rng([seed, d, i])


def random_instance(rng, d, vmin=3, vmax=15, dist="uniform", alpha=1.0):
    axis = AXES[rng.integers(3)]
    budgets = tuple(int(k) for k in rng.integers(1, d, size=3))      # 1 .. d-1
    allowed = allowed_rankings(axis)                                   # 4 ranking indices
    counts = []
    for _ in range(d):
        n = int(rng.integers(vmin, vmax + 1))
        if dist == "uniform":
            probs = np.full(4, 0.25)
        elif dist == "dirichlet":
            probs = rng.dirichlet([alpha] * 4)
        else:
            raise ValueError(f"unknown distribution {dist!r}")
        draws = rng.multinomial(n, probs)
        row = [0] * 6
        for r, c in zip(allowed, draws):
            row[r] = int(c)
        counts.append(row)
    inst = Instance(d, axis, budgets, counts)
    inst.check()
    return inst


def generate(seed, d, i, vmin=3, vmax=15, dist="uniform", alpha=1.0):
    """Instance number i with d constituencies (reproducible from (seed, d, i))."""
    return random_instance(instance_rng(seed, d, i), d, vmin, vmax, dist, alpha)


def constituency_profiles(axis, max_voters):
    """All possible constituencies with 1..max_voters voters (as 6-entry count rows)."""
    allowed = allowed_rankings(axis)
    rows = []
    for n in range(1, max_voters + 1):
        for c in product(range(n + 1), repeat=4):
            if sum(c) == n:
                row = [0] * 6
                for r, x in zip(allowed, c):
                    row[r] = x
                rows.append(row)
    return rows


def exhaustive_instances(d, max_voters):
    """Generator over all instances described in the module docstring."""
    axis = AXES[1]  # a-b-c, without loss of generality (see docstring)
    rows = constituency_profiles(axis, max_voters)
    for budgets in product(range(1, d), repeat=3):
        for combo in combinations_with_replacement(range(len(rows)), d):
            yield Instance(d, axis, budgets, [list(rows[x]) for x in combo])
