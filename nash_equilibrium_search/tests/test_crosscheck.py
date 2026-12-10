"""
Fast checker vs simple checker on random small instances (all variants, all 6 tie-breaking
orders; payoff tables, PNE sets and 1-dev sets must be identical).
For a much larger run use:  python crosscheck.py --instances 500
"""

import unittest

from crosscheck import crosscheck_instance
from generate import generate


class TestCrossCheck(unittest.TestCase):
    def _run(self, d, n, vmin, vmax, dist, seed):
        for i in range(n):
            inst = generate(seed, d, i, vmin, vmax, dist, alpha=0.5)
            with self.subTest(d=d, i=i, dist=dist):
                self.assertEqual(crosscheck_instance(inst), [])

    def test_d2_tiny(self):
        self._run(2, 40, 1, 4, "uniform", 101)

    def test_d3_uniform(self):
        self._run(3, 30, 1, 6, "uniform", 102)

    def test_d3_dirichlet(self):
        self._run(3, 30, 1, 8, "dirichlet", 103)

    def test_d4(self):
        self._run(4, 4, 2, 9, "uniform", 104)


if __name__ == "__main__":
    unittest.main()
