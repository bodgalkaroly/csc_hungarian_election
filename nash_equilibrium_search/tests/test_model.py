"""
Unit tests for the rules (model.py), the strategy spaces, the generator, and the
building blocks of the fast checker. Expected values are computed by hand in comments.

Run all tests from the project folder with:   python -m unittest -v
"""

import unittest
from itertools import product

import numpy as np

import fast_checker as fast
from generate import exhaustive_instances, generate
from model import (AXES, RANKING_NAMES, RANKINGS, TIE_ORDERS, Instance, allowed_rankings,
                   constituency_compensation, is_single_peaked, largest_remainder, outcome,
                   plurality_winner, sincere_votes)
from simple_checker import all_strategies, is_one_candidate_change
from strategies import enumerate_strategies, neighbour_table

A, B, C = 0, 1, 2
ABC, BAC, CBA, BCA, ACB, CAB = (0, 1, 2), (1, 0, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1)


def row(**named):
    """Constituency count row from ranking names, e.g. row(abc=3, cba=2)."""
    return [named.get(name, 0) for name in RANKING_NAMES]


class TestSincereVoting(unittest.TestCase):
    def setUp(self):
        # 3 voters a>b>c, 2 voters c>b>a, 1 voter b>a>c
        self.r = row(abc=3, cba=2, bac=1)

    def test_everyone_runs(self):
        self.assertEqual(sincere_votes(self.r, {A, B, C}), [3, 1, 2])

    def test_favourite_absent(self):
        # a does not run: the a>b>c voters move to b -> b gets 3 + 1, c keeps 2
        self.assertEqual(sincere_votes(self.r, {B, C}), [0, 4, 2])
        # b does not run: b>a>c voter moves to a; c>b>a voters stay with c
        self.assertEqual(sincere_votes(self.r, {A, C}), [4, 0, 2])
        # only c runs: everybody votes c
        self.assertEqual(sincere_votes(self.r, {C}), [0, 0, 6])

    def test_two_steps_down(self):
        # c>b>a voters with only a running vote a (their last choice)
        self.assertEqual(sincere_votes(row(cba=5), {A}), [5, 0, 0])

    def test_nobody_runs(self):
        self.assertEqual(sincere_votes(self.r, set()), [0, 0, 0])


class TestPlurality(unittest.TestCase):
    def test_clear_winner(self):
        self.assertEqual(plurality_winner([1, 5, 2], {A, B, C}, ABC), B)

    def test_three_way_ties(self):
        self.assertEqual(plurality_winner([2, 2, 2], {A, B, C}, ABC), A)
        self.assertEqual(plurality_winner([2, 2, 2], {A, B, C}, CBA), C)
        self.assertEqual(plurality_winner([2, 2, 2], {A, B, C}, BCA), B)

    def test_two_way_tie(self):
        self.assertEqual(plurality_winner([2, 2, 1], {A, B, C}, ABC), A)
        self.assertEqual(plurality_winner([2, 2, 1], {A, B, C}, BAC), B)
        # c is first in the order but has fewer votes, so the a-b tie goes to the next: a
        self.assertEqual(plurality_winner([2, 2, 1], {A, B, C}, CAB), A)
        self.assertEqual(plurality_winner([2, 2, 1], {A, B, C}, CBA), B)

    def test_non_running_party_ignored(self):
        self.assertEqual(plurality_winner([9, 3, 3], {B, C}, ABC), B)
        self.assertEqual(plurality_winner([9, 3, 3], {B, C}, ACB), C)

    def test_running_with_zero_votes(self):
        # b runs, gets 0 votes, a gets everything
        self.assertEqual(plurality_winner([4, 0, 0], {A, B}, BAC), A)

    def test_empty_constituency(self):
        self.assertIsNone(plurality_winner([0, 0, 0], set(), ABC))


class TestCompensation(unittest.TestCase):
    def test_none(self):
        self.assertEqual(constituency_compensation([5, 3, 1], {A, B, C}, A, "none"), [0, 0, 0])

    def test_loser(self):
        self.assertEqual(constituency_compensation([5, 3, 1], {A, B, C}, A, "loser"), [0, 3, 1])

    def test_full(self):
        # winner surplus 5 - 3 - 1 = 1
        self.assertEqual(constituency_compensation([5, 3, 1], {A, B, C}, A, "full"), [1, 3, 1])

    def test_unopposed_winner(self):
        # runner-up votes 0 -> surplus 6 - 0 - 1 = 5
        self.assertEqual(constituency_compensation([6, 0, 0], {A}, A, "full"), [5, 0, 0])
        self.assertEqual(constituency_compensation([6, 0, 0], {A}, A, "loser"), [0, 0, 0])

    def test_opponent_with_zero_votes(self):
        # b runs but gets no votes: runner-up = 0, surplus 4; b's loser votes 0
        self.assertEqual(constituency_compensation([5, 0, 0], {A, B}, A, "full"), [4, 0, 0])

    def test_tie_won_seat(self):
        # 3-3 tie won by a via tie-breaking: surplus max(0, 3-3-1) = 0; b lost, transfers 3
        self.assertEqual(constituency_compensation([3, 3, 0], {A, B}, A, "full"), [0, 3, 0])
        self.assertEqual(constituency_compensation([3, 3, 0], {A, B}, A, "loser"), [0, 3, 0])
        # same tie, now won by b
        self.assertEqual(constituency_compensation([3, 3, 0], {A, B}, B, "full"), [3, 0, 0])

    def test_won_by_one(self):
        self.assertEqual(constituency_compensation([4, 3, 0], {A, B}, A, "full"), [0, 3, 0])

    def test_empty_constituency(self):
        for v in ("none", "loser", "full"):
            self.assertEqual(constituency_compensation([0, 0, 0], set(), None, v), [0, 0, 0])


class TestLargestRemainder(unittest.TestCase):
    def test_basic(self):
        # quotas 1.5, 0.9, 0.6 -> floors 1,0,0; 2 leftover seats to b (0.9) and c (0.6)
        self.assertEqual(largest_remainder([5, 3, 2], 3, ABC), [1, 1, 1])

    def test_exact_quotas(self):
        self.assertEqual(largest_remainder([10, 0, 0], 4, ABC), [4, 0, 0])
        self.assertEqual(largest_remainder([2, 1, 1], 4, ABC), [2, 1, 1])

    def test_remainders_need_exact_arithmetic(self):
        # quotas 5/6, 10/6, 15/6 -> floors 0,1,2; remainders 5/6, 4/6, 3/6 -> a and b
        self.assertEqual(largest_remainder([1, 2, 3], 5, ABC), [1, 2, 2])

    def test_three_way_remainder_tie(self):
        # each quota 2/3, two leftover seats go to the first two parties in the order
        self.assertEqual(largest_remainder([1, 1, 1], 2, ABC), [1, 1, 0])
        self.assertEqual(largest_remainder([1, 1, 1], 2, CBA), [0, 1, 1])
        self.assertEqual(largest_remainder([1, 1, 1], 2, CAB), [1, 0, 1])

    def test_two_way_remainder_tie(self):
        # quotas 1.5, 1.5, 0 -> floors 1, 1; one leftover seat, a-b tie
        self.assertEqual(largest_remainder([1, 1, 0], 3, ABC), [2, 1, 0])
        self.assertEqual(largest_remainder([1, 1, 0], 3, BAC), [1, 2, 0])
        self.assertEqual(largest_remainder([1, 1, 0], 3, CBA), [1, 2, 0])

    def test_total_is_always_d(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            T = [int(x) for x in rng.integers(0, 12, size=3)]
            if sum(T) == 0:
                continue
            for seats in range(1, 8):
                self.assertEqual(sum(largest_remainder(T, seats, ABC)), seats)

    def test_vectorised_matches_reference(self):
        rng = np.random.default_rng(1)
        T = rng.integers(0, 9, size=(3, 4000))
        T[0, T.sum(axis=0) == 0] = 1
        for seats in range(1, 8):
            for order in TIE_ORDERS:
                vec = fast.largest_remainder_vec(T, seats, order)
                for i in range(T.shape[1]):
                    ref = largest_remainder([int(x) for x in T[:, i]], seats, order)
                    self.assertEqual(list(vec[:, i]), ref)


class TestWholeProfile(unittest.TestCase):
    """A complete hand-computed example.

    d = 3, axis a-b-c, budgets 2, 2, 2.
      constituency 1: 4 x a>b>c, 3 x c>b>a
      constituency 2: 2 x b>a>c, 3 x c>b>a
      constituency 3: 1 x a>b>c, 2 x b>c>a
    List votes: a = 4+1 = 5, b = 2+2 = 4, c = 3+3 = 6.
    Profile a:{1,2} b:{2,3} c:{1}
      constituency 1, running {a,c}: a 4, c 3 -> a wins; c loses 3; a surplus 4-3-1 = 0
      constituency 2, running {a,b}: b gets 2 + 3 = 5, a 0 -> b wins; surplus 5-0-1 = 4
      constituency 3, running {b}:   b gets 3 unopposed;       surplus 3-0-1 = 2
    Constituency seats a 1, b 2, c 0.
      none : T = (5, 4, 6), S = 15: quotas 1, 0.8, 1.2 -> 1,0,1 + leftover to b -> (1,1,1)
      loser: T = (5, 4, 9), S = 18: quotas .83,.67,1.5 -> 0,0,1 + a, b       -> (1,1,1)
      full : T = (5,10, 9), S = 24: quotas .625,1.25,1.125 -> 0,1,1 + a      -> (1,1,1)
    """

    def setUp(self):
        self.inst = Instance(3, (0, 1, 2), (2, 2, 2),
                             [row(abc=4, cba=3), row(bac=2, cba=3), row(abc=1, bca=2)])
        self.profile = ({0, 1}, {1, 2}, {0})

    def test_outcome(self):
        self.assertEqual(self.inst.list_votes(), [5, 4, 6])
        o = outcome(self.inst, self.profile, "full")
        self.assertEqual(o["winners"], [A, B, B])
        self.assertEqual(o["constituency_seats"], [1, 2, 0])
        self.assertEqual(o["compensation"], [0, 6, 3])
        self.assertEqual(o["total_list_votes"], [5, 10, 9])
        self.assertEqual(o["list_seats"], [1, 1, 1])
        self.assertEqual(o["payoffs"], (2, 3, 1))
        self.assertEqual(outcome(self.inst, self.profile, "loser")["total_list_votes"], [5, 4, 9])
        self.assertEqual(outcome(self.inst, self.profile, "none")["total_list_votes"], [5, 4, 6])

    def test_empty_profile(self):
        # nobody runs anywhere: no constituency seats, list seats from V = (5,4,6) -> (1,1,1)
        o = outcome(self.inst, (set(), set(), set()), "full")
        self.assertEqual(o["winners"], [None, None, None])
        self.assertEqual(o["constituency_seats"], [0, 0, 0])
        self.assertEqual(o["payoffs"], (1, 1, 1))

    def test_fast_payoff_matches(self):
        game = fast.FastGame(self.inst)
        idx = tuple(game.strategies[p].index(tuple(sorted(self.profile[p]))) for p in range(3))
        U = game.payoff_tables()
        self.assertEqual(tuple(int(U["full"][(p,) + idx]) for p in range(3)), (2, 3, 1))


class TestFastConstituencyTables(unittest.TestCase):
    def test_against_reference(self):
        rng = np.random.default_rng(2)
        counts = rng.integers(0, 5, size=(30, 6))
        counts[:, 0] += 1
        for order in TIE_ORDERS:
            votes, seat, loser, full = fast.constituency_tables(counts, order)
            for j in range(len(counts)):
                for R in range(8):
                    running = {p for p in range(3) if (R >> p) & 1}
                    v = sincere_votes(list(counts[j]), running)
                    w = plurality_winner(v, running, order)
                    self.assertEqual(list(votes[j, R]), v)
                    self.assertEqual(list(seat[j, R]), [int(p == w) for p in range(3)])
                    self.assertEqual(list(loser[j, R]),
                                     constituency_compensation(v, running, w, "loser"))
                    self.assertEqual(list(full[j, R]),
                                     constituency_compensation(v, running, w, "full"))


class TestStrategies(unittest.TestCase):
    def test_counts(self):
        # sum_{i<=k} C(d, i)
        self.assertEqual(len(enumerate_strategies(3, 2)), 7)
        self.assertEqual(len(enumerate_strategies(7, 6)), 127)
        self.assertEqual(len(enumerate_strategies(5, 1)), 6)
        self.assertEqual(enumerate_strategies(4, 2)[0], ())

    def test_same_as_simple_checker(self):
        for d in range(2, 7):
            for k in range(1, d):
                self.assertEqual({frozenset(s) for s in enumerate_strategies(d, k)},
                                 set(all_strategies(d, k)))

    def test_neighbours(self):
        for d in range(2, 7):
            for k in range(1, d):
                strats = enumerate_strategies(d, k)
                table = neighbour_table(strats, d)
                for s, S in enumerate(strats):
                    got = set(table[s]) - {s}
                    want = {t for t, T in enumerate(strats)
                            if is_one_candidate_change(frozenset(S), frozenset(T))}
                    self.assertEqual(got, want)

    def test_one_candidate_change(self):
        f = frozenset
        self.assertTrue(is_one_candidate_change(f({1}), f({1, 2})))      # add
        self.assertTrue(is_one_candidate_change(f({1, 2}), f({2})))      # withdraw
        self.assertTrue(is_one_candidate_change(f({1, 2}), f({1, 3})))   # move
        self.assertFalse(is_one_candidate_change(f({1}), f({2, 3})))     # move + add
        self.assertFalse(is_one_candidate_change(f({1, 2}), f({3, 4})))  # two moves
        self.assertFalse(is_one_candidate_change(f({1}), f({1})))        # no change


class TestGeneration(unittest.TestCase):
    def test_allowed_rankings(self):
        # the example from the project description, axis a-b-c
        names = {RANKING_NAMES[r] for r in allowed_rankings((0, 1, 2))}
        self.assertEqual(names, {"abc", "bac", "bca", "cba"})
        for axis in AXES:
            allowed = allowed_rankings(axis)
            self.assertEqual(len(allowed), 4)
            # the middle party is never ranked last
            self.assertTrue(all(RANKINGS[r][2] != axis[1] for r in allowed))

    def test_generated_rankings_are_single_peaked(self):
        for dist in ("uniform", "dirichlet"):
            for d in range(3, 8):
                for i in range(100):
                    inst = generate(7, d, i, 1, 20, dist, alpha=0.3)
                    inst.check()
                    for counts_j in inst.counts:
                        for r, n in enumerate(counts_j):
                            if n > 0:
                                self.assertTrue(is_single_peaked(RANKINGS[r], inst.axis))

    def test_budgets_and_voters_in_range(self):
        for d in range(3, 8):
            for i in range(100):
                inst = generate(3, d, i, 3, 15)
                self.assertTrue(all(1 <= k <= d - 1 for k in inst.budgets))
                self.assertTrue(all(3 <= sum(c) <= 15 for c in inst.counts))

    def test_reproducible(self):
        self.assertEqual(generate(5, 4, 17).to_dict(), generate(5, 4, 17).to_dict())
        self.assertNotEqual(generate(5, 4, 17).to_dict(), generate(6, 4, 17).to_dict())

    def test_json_round_trip(self):
        inst = generate(5, 5, 3, dist="dirichlet")
        self.assertEqual(Instance.from_dict(inst.to_dict()), inst)

    def test_exhaustive_count(self):
        # 1 or 2 voters over 4 rankings: 4 + 10 = 14 constituency types; d = 3 constituencies
        # as a multiset: C(14 + 2, 3) = 560; budgets: 2^3 = 8  ->  4480 instances
        self.assertEqual(sum(1 for _ in exhaustive_instances(3, 2)), 4480)


if __name__ == "__main__":
    unittest.main()
