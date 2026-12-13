import unittest
from itertools import product
from collections import Counter
import estatpython as ep


class Checks(unittest.TestCase):
    def test_exhaustive(self):
        for m in range(13):
            freq = Counter(map(sum, product((0, 1), repeat=m)))
            for b in range(m + 1):
                tails = [
                    sum(v for k, v in freq.items() if k <= b),
                    sum(v for k, v in freq.items() if k >= b),
                    sum(v for k, v in freq.items() if abs(2 * k - m) >= abs(2 * b - m)),
                ]
                for alt, tail in zip(("less", "greater", "two-sided"), tails):
                    self.assertEqual(ep.mcnemar(1, b, m - b, 0, alt).p, tail / (2**m))

    def test_identifiers(self):
        self.assertEqual(
            ep.paired({"x": 1, "y": 0}, {"y": 0, "x": 1}).counts, (1, 0, 0, 1)
        )
        self.assertRaises(ValueError, ep.paired, {"x": 1}, {"y": 1})
        self.assertRaises(ValueError, ep.paired, {"x": 2}, {"x": 1})

    def test_examples(self):
        self.assertAlmostEqual(ep.z_mean(4.6, 9, 1, 4).statistic, 1.8)
        self.assertAlmostEqual(ep.z_mean(4.6, 9, 1, 4).p, 0.07186063822585158)
        self.assertEqual(ep.sign([1] * 7 + [-1, 0]).p, 18 / 256)
        self.assertEqual(ep.fisher(4, 0, 0, 4).p, 2 / 70)
        self.assertEqual(ep.fisher(4, 0, 0, 4, "greater").p, 1 / 70)
        self.assertEqual(ep.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
        self.assertEqual(ep.holm([0.5, 0.5, 0.5]), [1, 1, 1])

    def test_invalid(self):
        self.assertRaises(ValueError, ep.holm, [float("nan")])
        self.assertRaises(ValueError, ep.sign, [0])
        self.assertRaises(ValueError, ep.mcnemar, 0, 0, 0, 0)
        self.assertRaises(ValueError, ep.fisher, 0, 0, 1, 2)
        self.assertRaises(ValueError, ep.mcnemar, 0, -1, 1, 2)


if __name__ == "__main__":
    unittest.main()
