"""
known_examples.py -- verified counterexample instances, used as regression tests and as
the hand-checkable examples in Task 3.

EXPECTED_PNE[name][variant] lists the number of pure Nash equilibria for the 6 tie orders,
in the order of model.TIE_ORDERS (a>b>c, a>c>b, b>a>c, b>c>a, c>a>b, c>b>a).
"""

from model import Instance

KNOWN = {
    "loser7": {
        "d": 3, "axis": "a-c-b", "budgets": {"a": 2, "b": 2, "c": 1},
        "constituencies": [{"bca": 1}, {"acb": 1, "cab": 1, "cba": 1},
                           {"acb": 1, "cab": 1, "cba": 1}],
    },
    "loser11_equal": {
        "d": 3, "axis": "a-c-b", "budgets": {"a": 2, "b": 2, "c": 2},
        "constituencies": [{"acb": 2, "cba": 1}, {"acb": 2, "cba": 1},
                           {"bca": 1, "cab": 2, "cba": 2}],
    },
    "full11_equal": {
        "d": 3, "axis": "a-b-c", "budgets": {"a": 2, "b": 2, "c": 2},
        "constituencies": [{"abc": 1, "bac": 1, "bca": 2, "cba": 1}, {"bac": 1, "cba": 2},
                           {"bac": 1, "cba": 2}],
    },
    "full14_equal": {
        "d": 3, "axis": "b-a-c", "budgets": {"a": 1, "b": 1, "c": 1},
        "constituencies": [{"abc": 3, "cab": 2}, {"abc": 3, "acb": 1},
                           {"abc": 1, "bac": 1, "cab": 3}],
    },
}

EXPECTED_PNE = {
    "loser7": {"none": [18] * 6, "loser": [0] * 6, "full": [6, 6, 2, 2, 6, 2]},
    "loser11_equal": {"none": [21] * 6, "loser": [0] * 6, "full": [14] * 6},
    "full11_equal": {"none": [21] * 6, "loser": [15] * 6, "full": [0] * 6},
    "full14_equal": {"full": [0] * 6},
}


def known_instance(name):
    return Instance.from_dict(KNOWN[name])
