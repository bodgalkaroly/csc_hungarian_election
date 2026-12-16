"""
Tests for the witness tools (improvement cycle, certificate) and for the experiment
bookkeeping. Real counterexamples may not exist, so the cycle / certificate code is tested
on a hand-made payoff table without a pure equilibrium (a 3-player 'matching pennies').
"""

import unittest

import numpy as np

import fast_checker as fast
import witness
from experiments import Collector, rows_for_instance, summary_table
from generate import generate


class FakeGame:
    """Minimal stand-in for FastGame: 2 strategies per party, all mutual neighbours."""
    n = (2, 2, 2)
    nbr = [np.array([[1], [0]])] * 3
    strategies = [[(), (0,)]] * 3


def no_pne_table():
    """a wants to match b, b wants to match c, c wants to differ from a.
    Payoff 1 for success, 0 otherwise. This game has no pure equilibrium."""
    U = np.zeros((3, 2, 2, 2), dtype=np.int8)
    for x, y, z in np.ndindex(2, 2, 2):
        U[0, x, y, z] = int(x == y)
        U[1, x, y, z] = int(y == z)
        U[2, x, y, z] = int(z != x)
    return U


class TestWitness(unittest.TestCase):
    def test_table_has_no_pne(self):
        U = no_pne_table()
        self.assertFalse(fast.pne_mask(U).any())
        self.assertFalse(fast.one_dev_mask(U, FakeGame.nbr).any())

    def test_improvement_cycle(self):
        U = no_pne_table()
        for notion in ("pne", "dev1"):
            steps = witness.improvement_cycle(FakeGame, U, notion)
            self.assertIsNotNone(steps)
            # every step is a strict improvement for the mover, and the cycle closes
            prof = steps[0][0]
            for (state, p, t) in steps:
                self.assertEqual(state, prof)
                new = list(prof)
                new[p] = t
                self.assertGreater(U[(p,) + tuple(new)], U[(p,) + prof])
                prof = tuple(new)
            self.assertEqual(prof, steps[0][0])

    def test_certificate_covers_every_profile(self):
        U = no_pne_table()
        rows = witness.certificate(FakeGame, U)
        self.assertEqual(len(rows), 8)
        for prof, u, p, t, v in rows:
            new = list(prof)
            new[p] = t
            self.assertEqual(v, U[(p,) + tuple(new)])
            self.assertGreater(v, u[p])

    def test_certificate_refuses_equilibrium(self):
        U = np.zeros((3, 2, 2, 2), dtype=np.int8)   # constant game: everything is a PNE
        with self.assertRaises(ValueError):
            witness.certificate(FakeGame, U)

    def test_cycle_none_when_equilibrium_reached(self):
        U = np.zeros((3, 2, 2, 2), dtype=np.int8)
        self.assertIsNone(witness.improvement_cycle(FakeGame, U))

    def test_shrink_candidates_respect_model(self):
        inst = generate(4, 5, 2)
        cands = list(witness._candidates(inst))
        self.assertTrue(cands)
        for c in cands:
            c.check()                                   # d, budgets, >= 1 voter, single-peaked
            self.assertGreaterEqual(c.d, 3)
            self.assertLess((c.d, c.total_voters(), sum(c.budgets)),
                            (inst.d, inst.total_voters(), sum(inst.budgets)))

    def test_report_runs_on_real_instance(self):
        inst = generate(1, 3, 0)
        text = witness.full_report(inst, "full", "pne")
        self.assertIn("Reference checker", text)


class TestBookkeeping(unittest.TestCase):
    def test_rows_and_summary(self):
        inst = generate(1, 3, 5)
        _, res = fast.analyse(inst)
        rows = rows_for_instance(inst, res, {"instance": "x", "seed": 1, "i": 5,
                                             "dist": "uniform"}, 0.0)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertIn(r["pne_status"], ("all", "some", "none"))
            self.assertLessEqual(r["min_pne"], r["n_pne"])
            self.assertLessEqual(r["n_pne"], r["max_pne"])
            # every PNE is also a one-candidate-deviation equilibrium
            self.assertLessEqual(r["n_pne"], r["n_dev1"])
        self.assertIn("full", summary_table(rows))

    def test_collector_classification(self):
        inst = generate(1, 3, 5)
        order_counts = {o: {"n_pne": 0, "n_dev1": 0, "out_pne": 0, "out_dev1": 0}
                        for o in fast.TIE_ORDERS}
        fake = {"full": order_counts}
        c = Collector(".")
        c.add(inst, fake, {"instance": "fake"})
        self.assertEqual(len(c.full), 2)          # pne and dev1 both 'none'
        self.assertIn(("full", "pne"), c.smallest)


if __name__ == "__main__":
    unittest.main()
