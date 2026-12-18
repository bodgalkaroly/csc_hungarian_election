"""
model.py -- the nomination game, written as plainly as possible.

This module is the *reference* definition of the game. It is used by
  * the simple (loop-based) checker, and
  * the unit tests, which check these functions against hand-computed examples.
The fast numpy checker deliberately does NOT import any rule from this module
(it only uses the data format), so the two checkers are independent
implementations of the same rules.

Conventions
-----------
Parties are numbered 0, 1, 2 and printed as 'a', 'b', 'c'.
Constituencies are numbered 0 .. d-1 internally and printed as 1 .. d.
A ranking is a tuple of party indices, most preferred first, e.g. (0, 1, 2) = a > b > c.
A tie-breaking order is also a tuple of party indices, highest priority first;
(0, 1, 2) means a > b > c, i.e. a wins every tie it is involved in.
A strategy of a party is a set of constituency indices (where it runs a candidate).
A profile is a tuple (S_a, S_b, S_c) of three strategies.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations

PARTIES = ("a", "b", "c")

# All 6 strict rankings of the three parties, in a fixed order. Voter data is stored as
# counts[j][r] = number of voters in constituency j whose ranking is RANKINGS[r].
RANKINGS = tuple(permutations(range(3)))
RANKING_NAMES = tuple("".join(PARTIES[p] for p in r) for r in RANKINGS)  # 'abc', 'acb', ...

# The three possible left-right axes, written (left, middle, right). An axis and its mirror
# image (c-b-a vs a-b-c) give the same single-peaked rankings, so only the middle matters.
AXES = ((1, 0, 2), (0, 1, 2), (0, 2, 1))  # middle a, middle b, middle c

# All 6 possible tie-breaking orders; the default is a > b > c.
TIE_ORDERS = tuple(permutations(range(3)))
DEFAULT_ORDER = (0, 1, 2)

# Compensation-vote variants.
VARIANTS = ("none", "loser", "full")


# Instances WITHOUT the single-peakedness restriction use axis = None (written "unrestricted"
# in JSON). Then all 6 rankings are allowed; every other rule of the game is unchanged.
# Only the paper's Proposition 1 needs this; all random searches use a real axis.
UNRESTRICTED = None


def axis_name(axis):
    if axis is UNRESTRICTED:
        return "unrestricted"
    return "-".join(PARTIES[p] for p in axis)


def order_name(order):
    return ">".join(PARTIES[p] for p in order)


def is_single_peaked(ranking, axis):
    """General definition: a ranking is single-peaked w.r.t. an axis iff, for every k,
    the k most preferred parties form an interval (consecutive block) of the axis."""
    position = {p: i for i, p in enumerate(axis)}
    for k in range(1, len(ranking) + 1):
        places = sorted(position[p] for p in ranking[:k])
        if places[-1] - places[0] != k - 1:
            return False
    return True


def allowed_rankings(axis):
    """Indices (into RANKINGS) of the 4 rankings that are single-peaked w.r.t. the axis
    (all 6 rankings if the instance is unrestricted, axis = None)."""
    if axis is UNRESTRICTED:
        return list(range(len(RANKINGS)))
    return [r for r, ranking in enumerate(RANKINGS) if is_single_peaked(ranking, axis)]


@dataclass
class Instance:
    d: int              # number of constituencies
    axis: tuple         # (left, middle, right) party indices, or None = unrestricted
    budgets: tuple      # (k_a, k_b, k_c)
    counts: list        # counts[j][r]: voters in constituency j with ranking RANKINGS[r]

    def total_voters(self):
        return sum(sum(row) for row in self.counts)

    def list_votes(self):
        """V_p = number of voters (over all constituencies) who rank p first.
        List votes do not depend on the nominations."""
        V = [0, 0, 0]
        for row in self.counts:
            for r, n in enumerate(row):
                V[RANKINGS[r][0]] += n
        return V

    def check(self):
        """Raise an error if the instance violates the model's assumptions."""
        assert len(self.counts) == self.d
        assert all(1 <= k <= self.d - 1 for k in self.budgets), "need 1 <= k_p <= d-1"
        ok = set(allowed_rankings(self.axis))
        for row in self.counts:
            assert len(row) == 6 and sum(row) >= 1
            assert all(n >= 0 for n in row)
            assert all(n == 0 for r, n in enumerate(row) if r not in ok), "not single-peaked"

    # --- (de)serialisation for JSON files ---------------------------------------------------
    def to_dict(self):
        return {
            "d": self.d,
            "axis": axis_name(self.axis),
            "budgets": {PARTIES[p]: self.budgets[p] for p in range(3)},
            "constituencies": [
                {RANKING_NAMES[r]: n for r, n in enumerate(row) if n > 0} for row in self.counts
            ],
            "total_voters": self.total_voters(),
        }

    @staticmethod
    def from_dict(data):
        if data["axis"] == axis_name(UNRESTRICTED):
            axis = UNRESTRICTED
        else:
            axis = tuple(PARTIES.index(x) for x in data["axis"].split("-"))
        budgets = tuple(data["budgets"][x] for x in PARTIES)
        counts = [[c.get(name, 0) for name in RANKING_NAMES] for c in data["constituencies"]]
        return Instance(data["d"], axis, budgets, counts)

    def describe(self):
        """Readable multi-line description, for printing counterexamples."""
        allowed = allowed_rankings(self.axis)
        lines = [
            f"d = {self.d} constituencies, axis {axis_name(self.axis)}, "
            f"budgets k_a={self.budgets[0]}, k_b={self.budgets[1]}, k_c={self.budgets[2]}, "
            f"{self.total_voters()} voters",
            "  constituency | " + " | ".join(f"{RANKING_NAMES[r]:>4}" for r in allowed) + " | total",
        ]
        for j, row in enumerate(self.counts):
            lines.append(f"  {j + 1:>12} | " + " | ".join(f"{row[r]:>4}" for r in allowed)
                         + f" | {sum(row):>5}")
        V = self.list_votes()
        lines.append("  list votes V: " + ", ".join(f"{PARTIES[p]}={V[p]}" for p in range(3)))
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------
# Constituency tier
# ------------------------------------------------------------------------------------------

def sincere_votes(counts_j, running):
    """Every voter votes for her highest-ranked party among those running in her constituency.
    Returns votes[p] for p = a, b, c (0 for parties that do not run)."""
    votes = [0, 0, 0]
    for ranking, n in zip(RANKINGS, counts_j):
        for p in ranking:          # walk down the ranking ...
            if p in running:       # ... until we meet a party that runs here
                votes[p] += n
                break
    return votes


def plurality_winner(votes, running, order):
    """Running party with most votes; ties go to the party earliest in `order`.
    Returns None if nobody runs (the seat stays empty)."""
    best = None
    for p in order:                # parties in priority order
        if p in running and (best is None or votes[p] > votes[best]):
            best = p               # strict '>' keeps the higher-priority party on ties
    return best


def runner_up_votes(votes, running, winner):
    """Highest vote count among the other running parties; 0 if the winner is unopposed."""
    others = [votes[q] for q in running if q != winner]
    return max(others) if others else 0


def constituency_compensation(votes, running, winner, variant):
    """Compensation votes generated in ONE constituency.
      none : nothing
      loser: every running party that lost transfers all its votes
      full : loser votes, plus the winner transfers max(0, own - runner_up - 1)"""
    comp = [0, 0, 0]
    if variant == "none":
        return comp
    for p in running:
        if p != winner:
            comp[p] += votes[p]
    if variant == "full" and winner is not None:
        surplus = votes[winner] - runner_up_votes(votes, running, winner) - 1
        comp[winner] += max(0, surplus)
    return comp


# ------------------------------------------------------------------------------------------
# List tier
# ------------------------------------------------------------------------------------------

def largest_remainder(totals, seats, order):
    """Largest remainder (Hare) method with exact rational arithmetic.
    Each party gets floor(seats * T_p / sum T); the leftover seats go one at a time to the
    parties with the largest remainders, ties broken by `order`."""
    S = sum(totals)
    if S <= 0:
        raise ValueError("total list votes must be positive")
    quotas = [Fraction(seats * t, S) for t in totals]
    alloc = [q.numerator // q.denominator for q in quotas]          # floor of each quota
    remainders = [q - a for q, a in zip(quotas, alloc)]
    leftover = seats - sum(alloc)
    priority = {p: i for i, p in enumerate(order)}
    ranked = sorted(range(3), key=lambda p: (-remainders[p], priority[p]))
    for p in ranked[:leftover]:
        alloc[p] += 1
    return alloc


# ------------------------------------------------------------------------------------------
# Whole game
# ------------------------------------------------------------------------------------------

def outcome(inst, profile, variant, order=DEFAULT_ORDER):
    """Everything that happens for one strategy profile. Returns a dict with
    constituency winners, constituency seats, compensation votes, total list votes,
    list seats and payoffs."""
    for p in range(3):
        assert len(profile[p]) <= inst.budgets[p], "budget exceeded"
        assert all(0 <= j < inst.d for j in profile[p])
    winners, seats, comp = [], [0, 0, 0], [0, 0, 0]
    for j in range(inst.d):
        running = {p for p in range(3) if j in profile[p]}
        votes = sincere_votes(inst.counts[j], running)
        w = plurality_winner(votes, running, order)
        winners.append(w)
        if w is not None:
            seats[w] += 1
        c = constituency_compensation(votes, running, w, variant)
        comp = [comp[p] + c[p] for p in range(3)]
    V = inst.list_votes()
    T = [V[p] + comp[p] for p in range(3)]
    list_seats = largest_remainder(T, inst.d, order)
    return {
        "winners": winners,
        "constituency_seats": seats,
        "compensation": comp,
        "total_list_votes": T,
        "list_seats": list_seats,
        "payoffs": tuple(seats[p] + list_seats[p] for p in range(3)),
    }


def payoffs(inst, profile, variant, order=DEFAULT_ORDER):
    return outcome(inst, profile, variant, order)["payoffs"]


def profile_name(profile):
    """E.g. 'a:{1,3} b:{} c:{2}' (constituencies numbered from 1)."""
    return " ".join(
        f"{PARTIES[p]}:{{{','.join(str(j + 1) for j in sorted(profile[p]))}}}" for p in range(3)
    )
