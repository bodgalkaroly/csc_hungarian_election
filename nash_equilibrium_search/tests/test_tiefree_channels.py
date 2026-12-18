"""
Tests for the second analysis (tiefree.py, scaling.py, profile_outcomes.py, channels.py,
eq_properties.py) and regression tests for the verified counterexamples.

Run all tests from the nash_equilibrium_search folder:   python -m unittest -v
"""

import unittest

import numpy as np

import fast_checker as fast
import simple_checker as simple
from channels import (all_profitable_deviations, analyse_counterexample, channel_label,
                      list_gain_channels, lr_seats)
from eq_properties import condorcet_winner, equilibrium_properties
from known_examples import EXPECTED_PNE, KNOWN, known_instance
from model import (DEFAULT_ORDER, RANKING_NAMES, TIE_ORDERS, VARIANTS, Instance,
                   is_single_peaked, largest_remainder, RANKINGS)
from profile_outcomes import ExactTable
from scaling import invariance_problems, scaled
from tiefree import canonical_key, generate_tiefree, is_tie_free

A, B, C = 0, 1, 2


def row(**named):
    return [named.get(name, 0) for name in RANKING_NAMES]


class TestRegression(unittest.TestCase):
    """The verified counterexamples: number of PNE per tie order (TIE_ORDERS order)."""

    def test_fast_checker(self):
        for name, expected in EXPECTED_PNE.items():
            inst = known_instance(name)
            inst.check()
            _, res = fast.analyse(inst)
            for v, counts in expected.items():
                with self.subTest(name=name, variant=v):
                    self.assertEqual([res[v][o]["n_pne"] for o in TIE_ORDERS], counts)

    def test_simple_checker_agrees(self):
        # independent loop-based checker on the two hand-checkable examples
        for name, v in (("loser7", "loser"), ("full14_equal", "full"), ("loser7", "full")):
            inst = known_instance(name)
            for i, o in enumerate(TIE_ORDERS):
                _, pne, _ = simple.equilibria(inst, v, o)
                self.assertEqual(len(pne), EXPECTED_PNE[name][v][i])

    def test_known_examples_are_tie_free(self):
        for name in KNOWN:
            self.assertTrue(is_tie_free(known_instance(name)), name)


class TestTieFree(unittest.TestCase):
    def test_tie_detected(self):
        # 1 x a>b>c and 1 x c>b>a: with a and c running, a and c tie 1-1
        inst = Instance(3, (0, 1, 2), (1, 1, 1), [row(abc=1, cba=1), row(abc=3), row(cba=2)])
        self.assertFalse(is_tie_free(inst))

    def test_tie_with_three_running(self):
        # a>b>c 2, b>a>c 2, c>b>a 1: everyone runs -> a 2, b 2, c 1 tie at the top;
        # every two-party set has a unique winner (a-b: 2+... checked by the function)
        inst = Instance(3, (0, 1, 2), (1, 1, 1), [row(abc=2, bac=2, cba=1), row(abc=1), row(abc=1)])
        self.assertFalse(is_tie_free(inst))

    def test_tie_free_accepted(self):
        # 3 x a>b>c, 1 x c>b>a: every running set of >= 2 parties has a unique winner
        inst = Instance(3, (0, 1, 2), (1, 1, 1), [row(abc=3, cba=1), row(bac=1), row(cba=2)])
        self.assertTrue(is_tie_free(inst))

    def test_generator(self):
        for mode in ("random", "equal"):
            for d in (3, 4):
                for i in range(60):
                    inst, vmax, draws = generate_tiefree(11, d, i, mode)
                    inst.check()                                     # budgets, non-empty, SP
                    self.assertTrue(is_tie_free(inst))
                    self.assertIn(vmax, (2, 4, 6, 9))
                    self.assertGreaterEqual(draws, 1)
                    self.assertTrue(all(0 <= x <= vmax for r in inst.counts for x in r))
                    for r in inst.counts:
                        for k, x in enumerate(r):
                            if x:
                                self.assertTrue(is_single_peaked(RANKINGS[k], inst.axis))
                    if mode == "equal":
                        self.assertEqual(len(set(inst.budgets)), 1)

    def test_reproducible_and_canonical(self):
        a, _, _ = generate_tiefree(5, 3, 7, "random")
        b, _, _ = generate_tiefree(5, 3, 7, "random")
        self.assertEqual(a, b)
        perm = Instance(a.d, a.axis, a.budgets, list(reversed(a.counts)))
        self.assertEqual(canonical_key(a), canonical_key(perm))


class TestScaling(unittest.TestCase):
    def test_invariance_none_and_loser(self):
        rng = np.random.default_rng(0)
        insts = [known_instance(n) for n in KNOWN] + \
                [generate_tiefree(3, d, i, "random")[0] for d in (3, 4) for i in range(4)]
        for inst in insts:
            for t in (2, 3):
                for v in ("none", "loser"):
                    self.assertEqual(invariance_problems(inst, t, v, rng, n_spot=5), [])

    def test_full_is_not_scale_invariant(self):
        # sanity check that the comparison can fail: under full, scaling changes payoffs
        inst = known_instance("loser7")
        U1 = fast.FastGame(inst).payoff_tables()["full"]
        U2 = fast.FastGame(scaled(inst, 2)).payoff_tables()["full"]
        self.assertFalse(np.array_equal(U1, U2))


class TestExactTable(unittest.TestCase):
    def test_matches_fast_checker(self):
        for i in range(6):
            inst = generate_tiefree(9, 3, i, "random")[0]
            game = fast.FastGame(inst)
            for o in (DEFAULT_ORDER, TIE_ORDERS[5]):
                F = game.payoff_tables(o)
                for v in VARIANTS:
                    E = ExactTable(inst, v, o)
                    self.assertTrue(np.array_equal(E.U, F[v]))
                    self.assertTrue(np.array_equal(E.U, E.cs + E.ls))
                    V = np.array(inst.list_votes())[:, None, None, None]
                    self.assertTrue(np.array_equal(E.T, V + E.loser + E.surplus))
                    if v != "full":
                        self.assertFalse(E.surplus.any())
                    if v == "none":
                        self.assertFalse(E.loser.any())


class TestChannels(unittest.TestCase):
    """Hand-made list-seat examples, d = 3, order a>b>c, deviating party p = a.
    Old totals (1, 5, 5): quotas 3/11, 15/11, 15/11 -> floors 0,1,1; the leftover seat goes
    to the largest remainder 4/11 (b, tie with c broken for b) -> a has 0 list seats."""

    def test_farming_only(self):
        # a's total 1 -> 3: (3,5,5) quotas 9/13, 15/13, 15/13 -> a's remainder 9/13 is largest
        ch = list_gain_channels((1, 5, 5), (3, 5, 5), A, 3, (0, 1, 2))
        self.assertEqual((ch["old"], ch["new"], ch["own_cf"], ch["rival_cf"]), (0, 1, 1, 0))
        self.assertEqual(ch["label"], "farming-only")

    def test_suppression_only(self):
        # rivals 5,5 -> 2,2: (1,2,2) quotas 0.6, 1.2, 1.2 -> a gets the leftover seat
        ch = list_gain_channels((1, 5, 5), (1, 2, 2), A, 3, (0, 1, 2))
        self.assertEqual((ch["old"], ch["new"], ch["own_cf"], ch["rival_cf"]), (0, 1, 0, 1))
        self.assertEqual(ch["label"], "suppression-only")

    def test_both(self):
        ch = list_gain_channels((1, 5, 5), (3, 2, 2), A, 3, (0, 1, 2))
        self.assertEqual((ch["old"], ch["new"], ch["own_cf"], ch["rival_cf"]), (0, 1, 1, 1))
        self.assertEqual(ch["label"], "both")

    def test_joint_only(self):
        # old (1,1,3): quotas .6,.6,1.8 -> floors 0,0,1; leftover 2 to c (.8) and a (.6, tie
        # with b broken for a) -> a = 1.  new (3,1,1) -> (2,1,0), a = 2.
        # own cf (3,1,3): quotas 9/7, 3/7, 9/7 -> floors 1,0,1; leftover to b -> a = 1.
        # rival cf (1,1,1): one seat each -> a = 1.  Neither alone gains; together they do.
        ch = list_gain_channels((1, 1, 3), (3, 1, 1), A, 3, (0, 1, 2))
        self.assertEqual((ch["old"], ch["new"], ch["own_cf"], ch["rival_cf"]), (1, 2, 1, 1))
        self.assertEqual(ch["label"], "joint-only")

    def test_label_function(self):
        self.assertEqual(channel_label(True, False), "farming-only")
        self.assertEqual(channel_label(False, True), "suppression-only")
        self.assertEqual(channel_label(True, True), "both")
        self.assertEqual(channel_label(False, False), "joint-only")

    def test_counterfactual_lr_cross_check(self):
        # cached model.py LR vs the fast checker's independent integer implementation
        rng = np.random.default_rng(4)
        T = rng.integers(0, 15, size=(3, 3000))
        T[0, T.sum(axis=0) == 0] = 1
        for d in (3, 4):
            for o in TIE_ORDERS:
                vec = fast.largest_remainder_vec(T, d, o)
                for i in range(0, 3000, 7):
                    t = tuple(int(x) for x in T[:, i])
                    self.assertEqual(lr_seats(t, d, o), tuple(int(x) for x in vec[:, i]))
                    self.assertEqual(list(lr_seats(t, d, o)), largest_remainder(list(t), d, o))

    def test_deviations_are_exactly_the_profitable_ones(self):
        inst = known_instance("loser7")
        E = ExactTable(inst, "loser")
        count = 0
        for p, f, best in all_profitable_deviations(E):
            self.assertTrue((f["dU"] > 0).all())
            self.assertTrue((f["dU"] == f["dcs"] + f["dls"]).all())
            count += len(best)
        # brute force count with loops
        n = E.n
        brute = 0
        for idx in np.ndindex(*n):
            for p in range(3):
                for t in range(n[p]):
                    alt = list(idx)
                    alt[p] = t
                    if E.U[(p,) + tuple(alt)] > E.U[(p,) + idx]:
                        brute += 1
        self.assertEqual(count, brute)

    def test_loser7_cycle_labels(self):
        # first two cycle moves (see summary.md): b farms (moves to lose in 3 and collects
        # loser votes), then c suppresses b's loser votes by moving next to it
        _, _, _, _, steps, moves = analyse_counterexample(known_instance("loser7"), "loser",
                                                          DEFAULT_ORDER)
        labels = [(m[1], m[3]["driven"], m[3]["channel"]) for m in moves]
        self.assertIn((B, "list", "farming-only"), labels)
        self.assertIn((C, "list", "suppression-only"), labels)


class TestCondorcet(unittest.TestCase):
    def test_majority_first_choice(self):
        self.assertEqual(condorcet_winner(row(abc=2, bca=1)), A)

    def test_median_voter(self):
        # 2 x a>b>c, 2 x c>b>a, 1 x b>a>c: b beats a 3-2 and c 3-2
        self.assertEqual(condorcet_winner(row(abc=2, cba=2, bac=1)), B)

    def test_no_strict_winner(self):
        # 1 x a>b>c, 1 x c>b>a: b ties with a and with c -> no strict Condorcet winner
        self.assertIsNone(condorcet_winner(row(abc=1, cba=1)))

    def test_properties_of_profile(self):
        inst = Instance(3, (0, 1, 2), (2, 2, 2),
                        [row(abc=2, bca=1), row(cba=2, bac=1), row(abc=1, cba=1)])
        cw = [condorcet_winner(r) for r in inst.counts]
        self.assertEqual(cw, [A, C, None])
        # a runs in 1, c runs in 1 and 2, b nowhere -> constituency 3 empty
        props = equilibrium_properties(inst, ({0}, set(), {0, 1}), "none", cw)
        self.assertAlmostEqual(props["empty_share"], 1 / 3)
        self.assertAlmostEqual(props["contested_share"], 1 / 3)
        self.assertAlmostEqual(props["uncontested_share"], 1 / 3)
        # constituency 1: a 2 vs c 1 -> a wins (CW a); constituency 2: c unopposed (CW c)
        self.assertEqual(props["cw_rate"], 1.0)
        self.assertAlmostEqual(props["budget_use"], (1 / 2 + 0 / 2 + 2 / 2) / 3)
        self.assertEqual(props["mid_candidates"], 0)            # b is the middle party


if __name__ == "__main__":
    unittest.main()
