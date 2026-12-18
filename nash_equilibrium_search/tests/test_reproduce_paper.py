"""
Tests for reproduce_paper.py and for unrestricted (not single-peaked) instances.
"""

import unittest

import fast_checker as fast
import reproduce_paper as rp
import simple_checker as simple
from model import AXES, TIE_ORDERS, UNRESTRICTED, VARIANTS, Instance, allowed_rankings


class TestUnrestrictedInstances(unittest.TestCase):
    def setUp(self):
        self.prop1 = Instance.from_dict(rp.EXAMPLES[0]["instance"])

    def test_all_rankings_allowed(self):
        self.assertEqual(allowed_rankings(UNRESTRICTED), [0, 1, 2, 3, 4, 5])
        self.prop1.check()                                   # must not raise
        self.assertIn("unrestricted", self.prop1.describe())

    def test_json_round_trip(self):
        self.assertIs(self.prop1.axis, UNRESTRICTED)
        self.assertEqual(Instance.from_dict(self.prop1.to_dict()), self.prop1)

    def test_real_axes_still_restrict(self):
        # the Proposition 1 voters are not single-peaked on any axis
        for axis in AXES:
            self.assertEqual(len(allowed_rankings(axis)), 4)
            with self.assertRaises(AssertionError):
                Instance(2, axis, (1, 1, 1), self.prop1.counts).check()

    def test_proposition_1_both_checkers(self):
        _, res = fast.analyse(self.prop1)
        for v in VARIANTS:
            for o in TIE_ORDERS:
                _, pne, _ = simple.equilibria(self.prop1, v, o)
                self.assertEqual(res[v][o]["n_pne"], len(pne))
                if v == "none":
                    self.assertEqual(len(pne), 0)


class TestSearchSplit(unittest.TestCase):
    def test_result_does_not_depend_on_the_split(self):
        quiet = lambda *args, **kwargs: None                 # noqa: E731
        one = rp.run_search(instances=60, chunk=60, log=quiet)
        many = rp.run_search(instances=60, chunk=7, log=quiet)
        self.assertEqual(one, many)


class TestChecksCanFail(unittest.TestCase):
    """A wrong claim must be reported as FAIL."""

    def setUp(self):
        self.saved, rp.RESULTS[:] = list(rp.RESULTS), []

    def tearDown(self):
        rp.RESULTS[:] = self.saved

    def failures(self):
        return [text for ok, text in rp.RESULTS if not ok]

    def test_wrong_pne_count(self):
        rp.check_example(dict(rp.EXAMPLES[1], pne={"none": 5}))
        self.assertEqual(len(self.failures()), 1)

    def test_wrong_seats_in_cycle(self):
        cycle = list(rp.EXAMPLES[2]["cycle"])
        cycle[0] = ((1, 3, 2), (3, 1, 2))
        rp.check_example(dict(rp.EXAMPLES[2], cycle=cycle))
        self.assertEqual(len(self.failures()), 1)


if __name__ == "__main__":
    unittest.main()
