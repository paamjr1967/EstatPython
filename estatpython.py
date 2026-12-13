"""EstatPython: transparent small-sample comparisons (MIT)."""

from fractions import Fraction
from math import comb, erfc, isfinite, sqrt
from typing import NamedTuple

__version__ = "0.1.0"


class Result(NamedTuple):
    method: str
    alternative: str
    counts: tuple
    estimate: float
    statistic: float
    p: float


def _counts(*values):
    if any(type(i) is not int or i < 0 for i in values):
        raise ValueError("Counts must be nonnegative integers.")


def _tail(less, greater, alternative):
    if alternative == "less":
        return less
    if alternative == "greater":
        return greater
    if alternative == "two-sided":
        return min(1.0, 2 * min(less, greater))
    raise ValueError("Use less, greater or two-sided.")


def z_mean(mean, n, sigma, null=0.0, alternative="two-sided"):
    """Normal population, known population standard deviation."""
    _counts(n)
    if not n or sigma <= 0 or not all(map(isfinite, (mean, sigma, null))):
        raise ValueError("Invalid mean, sample size, scale or null.")
    z = (mean - null) * sqrt(n) / sigma
    p = _tail(erfc(-z / sqrt(2)) / 2, erfc(z / sqrt(2)) / 2, alternative)
    return Result("z_mean", alternative, (n,), mean - null, z, p)


def _fair(k, n, alternative):
    # Sum only the smaller tail, including the observed outcome.
    term = total = 1
    for i in range(min(k, n - k)):
        term = term * (n - i) // (i + 1)
        total += term
    den = 1 << n
    small, large = total / den, (den - total + term) / den
    return _tail(*((small, large) if 2 * k <= n else (large, small)), alternative)


def sign(differences, alternative="two-sided"):
    """Test equal probabilities of positive and negative nonzero differences."""
    data = tuple(differences)
    if not data or not all(map(isfinite, data)):
        raise ValueError("Supply finite paired differences.")
    b = sum(int(x > 0) for x in data)
    c = sum(int(x < 0) for x in data)
    if not b + c:
        raise ValueError("No nonzero differences.")
    return Result(
        "sign",
        alternative,
        (b, c, len(data) - b - c),
        b / (b + c),
        b,
        _fair(b, b + c, alternative),
    )


def mcnemar(a, b, c, d, alternative="two-sided"):
    """Paired counts in order both positive, A only, B only, neither."""
    _counts(a, b, c, d)
    n = a + b + c + d
    if not n:
        raise ValueError("Empty table.")
    return Result(
        "mcnemar",
        alternative,
        (a, b, c, d),
        (b - c) / n,
        b,
        _fair(b, b + c, alternative),
    )


def paired(A, B, alternative="two-sided"):
    """Match binary outcomes by unique identifier in two mappings."""
    if A.keys() != B.keys():
        raise ValueError("Unmatched identifiers.")
    cells = [0] * 4
    for key, x in A.items():
        y = B[key]
        if x not in (0, 1) or y not in (0, 1):
            raise ValueError("Expected binary outcomes.")
        cells[3 - 2 * int(x) - int(y)] += 1
    return mcnemar(*cells, alternative=alternative)


def fisher(a, b, c, d, alternative="two-sided"):
    """Independent rows [success, failure]. Two-sided probability ordering."""
    _counts(a, b, c, d)
    r, s, k = a + b, c + d, a + c
    if not r or not s:
        raise ValueError("Each group must contain observations.")

    def weight(i):
        return comb(r, i) * comb(s, k - i)

    obs = weight(a)
    left = right = extreme = 0
    for i in range(max(0, k - s), min(r, k) + 1):
        w = weight(i)
        if w <= obs:
            extreme += w
        if i <= a:
            left += w
        if i >= a:
            right += w
    den = comb(r + s, k)
    p = (
        extreme / den
        if alternative == "two-sided"
        else _tail(left / den, right / den, alternative)
    )
    return Result(
        "fisher",
        alternative,
        (a, b, c, d),
        float(Fraction(a, r) - Fraction(c, s)),
        a,
        p,
    )


def holm(values):
    """Return adjusted p-values in input order for one prespecified family."""
    p = list(values)
    if not p or any(not 0 <= x <= 1 for x in p):
        raise ValueError("Expected probabilities.")
    out = [0.0] * len(p)
    high = 0.0
    for i, j in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        high = min(1.0, max(high, (len(p) - i) * p[j]))
        out[j] = high
    return out
