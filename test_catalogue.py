"""Executable input examples for all 100 entries."""

import inspect
import unittest
import numpy as np
from scipy import stats
import catalogue as c


def examples():
    rng = np.random.default_rng(41)
    g = rng.normal(size=(4, 12))
    x, y = g[:2]
    a, b = rng.integers(0, 2, (2, 60))
    cube = rng.normal(size=(4, 3, 5))
    cells = [[15, 21], [8, 24]]
    counts = [21, 23, 16]
    angles = rng.normal(0.2, 0.29, (3, 16))
    args = {}

    def put(nums, *data):
        for i in nums:
            args[i] = data

    put([1, 15, 24, 89], abs(x), 1.0)
    put([2], x, y, 1)
    put([3], x, y, 1, 2)
    put([4], 5, 12, 0.4)
    put([5], 5, 12, 9, 17)
    put([6, 25], 32, 24)
    put([7, 20, 21, 33, 35, 45, 47, 63, 64, 65, 66, 67, 69, 71, 75, 88, 92], x)
    put(
        [8, 9, 10, 11, 12, 16, 17, 36, 46, 48, 49, 50, 52, 53, 58, 59, 68, 81, 93], x, y
    )
    put([13], 0.45, 24)
    put([14], 0.45, 24, 0.38, 31)
    put([18], g[:2].T, g[2:].T)
    put([19], [1, 2], [[0, 0], [1, 1]], [1, 1])
    put([22, 26, 28, 29, 30, 31, 32, 34, 51, 54, 55, 56, 57, 72, 73, 74, 77, 79], g)
    put([23, 39, 40, 41, 43, 44, 76], cells)
    put([27], g, [1, -1, 0, 0])
    put([37], counts, [20] * 3)
    put([38], counts)
    put([42], a.reshape(12, 5))
    put([60], x, 0, 1, 1)
    put([61], x, 1, 2)
    put([62, 90], a, 0.5, 0.75)
    put([70], 2 * a - 1)
    put([78, 80, 86, 87], cube)
    put([82], np.repeat(np.arange(4), 3), x)
    put([83], a, b)
    put([84], cells, [[12, 9], [10, 20]])
    put([85], g[:2].T, g[2])
    put([91], x, 0, 0.5)
    put([94], counts, [1 / 3] * 3)
    put([95, 96], angles[0])
    put([97, 98], *angles[:2])
    put([99, 100], angles)
    return args


class Catalogue(unittest.TestCase):
    def test_reference_checks(self):
        self.assertAlmostEqual(c.normal_mean([4.6] * 9, 1, 4)["statistic"], 1.8)
        self.assertAlmostEqual(
            c.normal_unequal([1.2] * 9, [1.7] * 16, 1, 2)["statistic"],
            -0.5 / np.sqrt(1 / 9 + 4 / 16),
        )
        self.assertAlmostEqual(
            c.student([2.1] * 4 + [3.1] + [4.1] * 4, 4)["statistic"], -2.7
        )
        self.assertAlmostEqual(
            c.pooled([3, 7] * 8, [2, 6] * 8)["statistic"], np.sqrt(15 / 8)
        )
        self.assertAlmostEqual(c.fisher_exact([[4, 0], [0, 4]])["p"], 2 / 70)
        self.assertAlmostEqual(c.durbin_watson([1, -1, 1, -1])["statistic"], 3.0)
        self.assertAlmostEqual(
            c.poisson_counts(10, 7)["p"], stats.binomtest(10, 17).pvalue
        )
        self.assertAlmostEqual(c.concordance([[1, 2, 3]] * 4)["statistic"], 1.0)
        self.assertAlmostEqual(c.uniform_centre([-1, 1])["p"], 1.0)
        self.assertEqual(c.sequential_binary([1] * 30, 0.2, 0.8)["decision"], "H1")
        self.assertEqual(c.sequential_binary([0] * 30, 0.2, 0.8)["decision"], "H0")
        self.assertEqual(c.sequential_binary([0, 1], 0.2, 0.8)["decision"], "continue")

    def test_coverage(self):
        self.assertEqual(set(c.TESTS), set(range(1, 101)))
        self.assertEqual(set(examples()), set(c.TESTS))


def make_case(i):
    def check(self):
        opts = (
            {"reps": 199} if "reps" in inspect.signature(c.TESTS[i]).parameters else {}
        )
        r = c.run(i, *examples()[i], **opts)
        self.assertTrue(r)
        for item in [r] if "statistic" in r else r.values():
            self.assertTrue(np.isfinite(item["statistic"]).all())
            if item["p"] is not None:
                self.assertTrue(
                    np.all((np.asarray(item["p"]) >= 0) & (np.asarray(item["p"]) <= 1))
                )

    return check


for i in range(1, 101):
    setattr(Catalogue, f"test_{i:03}_{c.TESTS[i].__name__}", make_case(i))
