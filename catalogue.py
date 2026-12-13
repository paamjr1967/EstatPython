"""Experimental statistical catalogue. Numbers follow Kanji (2006), 3rd ed.
See README.md for assumptions, conventions and departures from tabulated tests.
"""

import numpy as np
from scipy import stats as st
from scipy.special import i0e, i1e
from scipy.optimize import brentq
from estatpython import fisher, sign
from functools import wraps

TESTS = {}


def entry(number):
    def register(fn):
        @wraps(fn)
        def checked(*args, **kwargs):
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                result = fn(*args, **kwargs)
            return result

        TESTS[number] = checked
        return checked

    return register


def run(number, *args, **options):
    """Call by book number. See TESTS[number] for the named callable."""
    return TESTS[number](*args, **options)


def arr(x):
    a = np.asarray(x, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Expected finite observations")
    return a


def result(stat, p=None, **details):
    if not np.isfinite(stat).all() or (
        p is not None and not np.all((np.asarray(p) >= 0) & (np.asarray(p) <= 1))
    ):
        raise ValueError("Undefined statistic or probability")
    return dict(statistic=stat, p=p, **details)


def sp(obj):
    return result(obj.statistic, obj.pvalue)


def z(t):
    return result(t, 2 * st.norm.sf(abs(t)))


def F(t, a, b):
    return result(t, st.f.sf(t, a, b), df=(a, b))


def chi(t, k):
    return result(t, st.chi2.sf(t, k), df=k)


def central(t, dist):
    return result(t, min(1.0, 2 * min(dist.cdf(t), dist.sf(t))))


def mc(obs, draw, reps, seed, side="high"):
    if reps < 1:
        raise ValueError("Positive simulation count required")
    rng = np.random.default_rng(seed)
    vals = np.asarray([draw(rng) for _ in range(reps)])
    if not np.isfinite(vals).all():
        raise ValueError("Undefined null statistic")
    tol = 1e-12 * max(1, abs(obs))
    hi = (1 + np.sum(vals >= obs - tol)) / (1 + reps)
    lo = (1 + np.sum(vals <= obs + tol)) / (1 + reps)
    return result(
        obs,
        hi if side == "high" else lo if side == "low" else min(1, 2 * min(hi, lo)),
        reps=reps,
        seed=seed,
    )


def groups(g):
    a = arr(g)
    if a.ndim != 2 or min(a.shape) < 2:
        raise ValueError("Use rectangular groups by observations")
    return a


def table(x):
    a = arr(x)
    if np.any(a < 0) or np.any(a != np.floor(a)):
        raise ValueError("Expected nonnegative integer frequencies")
    return a.astype(int)


def binary(x):
    a = arr(x)
    if not np.isin(a, [0, 1]).all():
        raise ValueError("Binary data required")
    return a


@entry(1)
def normal_mean(x, sigma, mu=0):
    if sigma <= 0:
        raise ValueError("Positive SD required")
    return z((arr(x).mean() - mu) * np.sqrt(len(x)) / sigma)


@entry(2)
def normal_equal(x, y, sigma):
    return normal_unequal(x, y, sigma, sigma)


@entry(3)
def normal_unequal(x, y, sigma_x, sigma_y):
    if min(sigma_x, sigma_y) <= 0:
        raise ValueError("Positive SD required")
    return z(
        (arr(x).mean() - arr(y).mean())
        / np.sqrt(sigma_x**2 / len(x) + sigma_y**2 / len(y))
    )


@entry(4)
def proportion(k, n, p0):
    if not (0 <= k <= n and 0 < p0 < 1):
        raise ValueError("Invalid count or probability")
    return z((k - n * p0) / np.sqrt(n * p0 * (1 - p0)))


@entry(5)
def proportions(k, n, h, m):
    if not (0 <= k <= n and 0 <= h <= m):
        raise ValueError("Invalid counts")
    p = (k + h) / (n + m)
    return z((k / n - h / m) / np.sqrt(p * (1 - p) * (1 / n + 1 / m)))


@entry(6)
def poisson_rates(k, h, t=1, u=1):
    if min(k, h) < 0 or min(t, u) <= 0:
        raise ValueError("Invalid counts or exposure")
    return z((k / t - h / u) / np.sqrt(k / t**2 + h / u**2))


@entry(7)
def student(x, mu=0):
    return sp(st.ttest_1samp(arr(x), mu))


@entry(8)
def pooled(x, y):
    return sp(st.ttest_ind(arr(x), arr(y)))


@entry(9)
def welch(x, y):
    return sp(st.ttest_ind(arr(x), arr(y), equal_var=False))


@entry(10)
def paired_t(x, y):
    return sp(st.ttest_rel(arr(x), arr(y)))


@entry(11)
def slope(x, y):
    fit = st.linregress(arr(x), arr(y))
    return result(fit.slope / fit.stderr, fit.pvalue, slope=fit.slope)


@entry(12)
def correlation(x, y):
    r, p = st.pearsonr(arr(x), arr(y))
    return result(r * np.sqrt((len(x) - 2) / (1 - r * r)), p, r=r)


@entry(13)
def fisher_z(r, n, rho=0):
    return z((np.arctanh(r) - np.arctanh(rho)) * np.sqrt(n - 3))


@entry(14)
def correlations(r, n, s, m):
    return z((np.arctanh(r) - np.arctanh(s)) / np.sqrt(1 / (n - 3) + 1 / (m - 3)))


@entry(15)
def variance(x, var0):
    if var0 <= 0:
        raise ValueError("Positive variance required")
    return central(arr(x).var(ddof=1) * (len(x) - 1) / var0, st.chi2(len(x) - 1))


@entry(16)
def variance_ratio(x, y):
    return central(
        arr(x).var(ddof=1) / arr(y).var(ddof=1), st.f(len(x) - 1, len(y) - 1)
    )


@entry(17)
def paired_variances(x, y):
    x, y = arr(x), arr(y)
    return sp(st.pearsonr(x + y, x - y))


@entry(18)
def hotelling(x, y):
    x, y = arr(x), arr(y)
    n, p = x.shape
    m = len(y)
    cov = ((n - 1) * np.cov(x.T) + (m - 1) * np.cov(y.T)) / (m + n - 2)
    delta = x.mean(0) - y.mean(0)
    t = n * m / (n + m) * delta @ np.linalg.solve(np.atleast_2d(cov), delta)
    return dict(F(t * (n + m - p - 1) / (p * (n + m - 2)), p, n + m - p - 1), T2=t)


@entry(19)
def discriminant(sample, centres, weights):
    scores = arr(centres) @ arr(weights)
    dist = np.abs(scores - arr(sample) @ arr(weights))
    return result(
        dist, group=int(dist.argmin()) if sum(dist == min(dist)) == 1 else None
    )


@entry(20)
def cumulants(x):
    x = arr(x)
    n = len(x)
    v = st.kstat(x, 2)
    u = st.kstat(x, 3) / v**1.5 * np.sqrt(n / 6)
    w = st.kstat(x, 4) / v**2 * np.sqrt(n / 24)
    return dict(chi(u * u + w * w, 2), skew_z=u, kurtosis_z=w)


@entry(21)
def dixon(x, upper=False, reps=9999, seed=0):
    n = len(x)
    if not 4 <= n <= 25:
        raise ValueError("Use 4 to 25 observations")

    def q(t):
        a = np.sort(-t if upper else t)
        return (a[1 + (n >= 11)] - a[0]) / (a[-1 - int(n >= 8) - int(n >= 14)] - a[0])

    return mc(q(arr(x)), lambda rng: q(rng.normal(size=n)), reps, seed)


@entry(22)
def anova(g):
    return sp(st.f_oneway(*map(arr, g)))


@entry(23)
def paired_proportions(cells):
    a, b, c, d = table(cells).ravel()
    n = a + b + c + d
    return z((b - c) * np.sqrt((n - 1) / (n * (b + c) - (b - c) ** 2)))


@entry(24)
def variance_upper(x, var0):
    if var0 <= 0:
        raise ValueError("Positive variance required")
    return chi((len(x) - 1) * arr(x).var(ddof=1) / var0, len(x) - 1)


@entry(25)
def poisson_counts(k, h):
    k, h = map(int, table([k, h]))
    a, b = max(k, h), min(k, h)
    if a == 0:
        raise ValueError("Empty counts")
    return result(a / (b + 1), min(1.0, 2 * st.f.sf(a / (b + 1), 2 * (b + 1), 2 * a)))


@entry(26)
def overall_mean(g, mu=0):
    a = groups(g)
    return dict(
        F(len(a) * (a.mean() - mu) ** 2 / a.mean(1).var(ddof=1), 1, len(a) - 1),
        homogeneity=anova(a),
    )


@entry(27)
def contrast(g, weights):
    a = groups(g)
    w = arr(weights)
    if not np.isclose(w.sum(), 0):
        raise ValueError("Contrast weights must sum to zero")
    return F(
        (w @ a.mean(1)) ** 2 * a.shape[1] / ((w @ w) * a.var(1, ddof=1).mean()),
        1,
        a.size - len(a),
    )


@entry(28)
def tukey(g):
    return sp(st.tukey_hsd(*map(arr, g)))


@entry(29)
def link_wallace(g, reps=9999, seed=0):
    a = groups(g)

    def f(x):
        return x.shape[1] * np.ptp(x.mean(1)) / np.ptp(x, axis=1).sum()

    return mc(f(a), lambda r: f(r.normal(size=a.shape)), reps, seed)


@entry(30)
def dunnett(g, seed=0):
    return sp(
        st.dunnett(*map(arr, g[1:]), control=arr(g[0]), rng=np.random.default_rng(seed))
    )


@entry(31)
def bartlett(g):
    return sp(st.bartlett(*map(arr, g)))


@entry(32)
def hartley(g, reps=9999, seed=0):
    a = groups(g)

    def f(x):
        return x.max() / x.min()

    return mc(f(a.var(1)), lambda r: f(r.chisquare(a.shape[1] - 1, len(a))), reps, seed)


@entry(33)
def range_sd(x, reps=9999, seed=0):
    def f(a):
        return np.ptp(a) / a.std(ddof=1)

    return mc(f(arr(x)), lambda r: f(r.normal(size=len(x))), reps, seed, "both")


@entry(34)
def cochran_c(g, reps=9999, seed=0):
    a = groups(g)

    def f(x):
        return x.max() / x.sum()

    return mc(f(a.var(1)), lambda r: f(r.chisquare(a.shape[1] - 1, len(a))), reps, seed)


@entry(35)
def ks_one(x, cdf="norm"):
    return sp(st.kstest(arr(x), cdf))


@entry(36)
def ks_two(x, y):
    return sp(st.ks_2samp(arr(x), arr(y)))


@entry(37)
def goodness(counts, expected, ddof=0):
    return sp(st.chisquare(table(counts), arr(expected), ddof=ddof))


@entry(38)
def uniform_counts(counts):
    return sp(st.chisquare(table(counts)))


@entry(39)
def fisher_exact(cells):
    a, b, c, d = map(int, table(cells).ravel())
    return result(a, fisher(a, b, c, d).p)


@entry(40)
def yates(cells):
    if np.shape(cells) != (2, 2):
        raise ValueError("Expected 2 by 2")
    return sp(st.chi2_contingency(table(cells), correction=True))


@entry(41)
def k_by_two(cells):
    if np.shape(cells)[1] != 2:
        raise ValueError("Expected two columns")
    return independence(cells)


@entry(42)
def cochran_q(x):
    a = binary(x)
    k = a.shape[1]
    r = a.sum(1)
    c = a.sum(0)
    return chi(k * (k - 1) * sum((c - c.mean()) ** 2) / (k * r.sum() - r @ r), k - 1)


@entry(43)
def two_by_k(cells):
    return k_by_two(table(cells).T)


@entry(44)
def independence(cells):
    return sp(st.chi2_contingency(table(cells), correction=False))


def diff(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("Matched vectors required")
    return arr(x) - arr(y)


@entry(45)
def one_sign(x, median=0):
    s = sign(arr(x) - median)
    return result(s.statistic, s.p)


@entry(46)
def paired_sign(x, y):
    return one_sign(diff(x, y))


@entry(47)
def signed_rank(x, centre=0):
    return sp(st.wilcoxon(arr(x) - centre))


@entry(48)
def paired_signed_rank(x, y):
    return signed_rank(diff(x, y))


@entry(49)
def inversion(x, y):
    return sp(st.mannwhitneyu(arr(x), arr(y)))


@entry(50)
def median_two(x, y):
    return median_k([x, y])


@entry(51)
def median_k(g):
    return sp(st.median_test(*map(arr, g), correction=False, ties="ignore"))


@entry(52)
def rank_sum(x, y):
    u = st.mannwhitneyu(arr(x), arr(y))
    return result(u.statistic + len(x) * (len(x) + 1) / 2, u.pvalue)


@entry(53)
def siegel_tukey(x, y):
    a = np.r_[arr(x), arr(y)]
    if np.unique(a).size != len(a):
        raise ValueError("Distinct observations required")
    order = list(np.argsort(a))
    v = np.empty(len(a))
    for j in range(len(a)):
        v[order.pop(-1 if j % 4 in (1, 2) else 0)] = j + 1
    return rank_sum(v[: len(x)], v[len(x) :])


@entry(54)
def kruskal(g):
    return sp(st.kruskal(*map(arr, g)))


@entry(55)
def rank_range(g, reps=9999, seed=0):
    a = st.rankdata(groups(g), axis=None).reshape(np.shape(g))

    def f(x):
        return np.ptp(x.sum(1))

    return mc(f(a), lambda r: f(r.permutation(a.ravel()).reshape(a.shape)), reps, seed)


@entry(56)
def rank_max(g, reps=9999, seed=0):
    a = st.rankdata(groups(g)).reshape(np.shape(g))

    def f(x):
        return max(x.sum(1))

    return mc(f(a), lambda r: f(r.permutation(a.ravel()).reshape(a.shape)), reps, seed)


@entry(57)
def steel(g, reps=9999, seed=0):
    a = groups(g)
    n = a.shape[1]

    def delta(x):
        v = x[1:, :, None] - x[0]
        return ((v > 0) + 0.5 * (v == 0)).sum((1, 2)) - n * n / 2

    def f(x):
        return np.max(np.abs(delta(x)))

    return dict(
        mc(f(a), lambda r: f(r.permutation(a.ravel()).reshape(a.shape)), reps, seed),
        centred_u=delta(a),
    )


@entry(58)
def spearman(x, y):
    return sp(st.spearmanr(arr(x), arr(y)))


@entry(59)
def kendall(x, y):
    return sp(st.kendalltau(arr(x), arr(y)))


def sequential(path, alpha, beta):
    if not (0 < alpha < 1 - beta < 1):
        raise ValueError("Invalid error limits")
    lo, hi = np.log([beta / (1 - alpha), (1 - beta) / alpha])
    for j, v in enumerate(arr(path), 1):
        if v <= lo or v >= hi:
            return result(v, decision="H0" if v <= lo else "H1", n=j)
    return result(v, decision="continue", n=j)


@entry(60)
def sequential_mean(x, mu0, mu1, sigma, alpha=0.05, beta=0.1):
    if sigma <= 0:
        raise ValueError("Positive SD required")
    return sequential(
        np.cumsum((arr(x) - (mu0 + mu1) / 2) * (mu1 - mu0) / sigma**2), alpha, beta
    )


@entry(61)
def sequential_sd(x, s0, s1, mu=0, alpha=0.05, beta=0.1):
    if min(s0, s1) <= 0:
        raise ValueError("Positive SD required")
    return sequential(
        np.cumsum(np.log(s0 / s1) + 0.5 * (arr(x) - mu) ** 2 * (1 / s0**2 - 1 / s1**2)),
        alpha,
        beta,
    )


@entry(62)
def sequential_binary(x, p0, p1, alpha=0.05, beta=0.1):
    if not (0 < p0 < 1 and 0 < p1 < 1):
        raise ValueError("Use interior probabilities")
    a = binary(x)
    return sequential(
        np.cumsum(a * np.log(p1 / p0) + (1 - a) * np.log((1 - p1) / (1 - p0))),
        alpha,
        beta,
    )


def random_order(x, f, reps, seed):
    a = arr(x)
    return mc(f(a), lambda r: f(r.permutation(a)), reps, seed, "both")


@entry(63)
def adjacency(x, reps=9999, seed=0):
    return random_order(
        x, lambda a: 1 - np.sum(np.diff(a) ** 2) / (2 * len(a) * a.var()), reps, seed
    )


@entry(64)
def serial(x, reps=9999, seed=0):
    def f(a):
        b = a - a.mean()
        return (b[1:] @ b[:-1]) / ((len(b) - 1) * b.var())

    return random_order(x, f, reps, seed)


@entry(65)
def turning_points(x, reps=9999, seed=0):
    def f(a):
        h = np.diff(a)
        return sum(h[1:] * h[:-1] < 0)

    return random_order(x, f, reps, seed)


@entry(66)
def increase_count(x, reps=9999, seed=0):
    return random_order(x, lambda a: sum(np.diff(a) > 0), reps, seed)


def runs(x):
    return 1 + np.count_nonzero(x[1:] != x[:-1])


@entry(67)
def difference_runs(x, reps=9999, seed=0):
    return random_order(x, lambda a: runs(np.sign(np.diff(a))), reps, seed)


@entry(68)
def pooled_runs(x, y, reps=9999, seed=0):
    a = np.r_[arr(x), arr(y)]
    if len(np.unique(a)) != len(a):
        raise ValueError("Distinct data required")
    return random_order(np.argsort(a) < len(x), runs, reps, seed)


@entry(69)
def median_runs(x, reps=9999, seed=0):
    a = arr(x) - np.median(x)
    a = a[a != 0]
    return random_order(a > 0, runs, reps, seed)


@entry(70)
def sign_positions(x):
    a = arr(x)
    if np.any(a == 0):
        raise ValueError("Supply positive or negative signs")
    return rank_sum(np.flatnonzero(a > 0), np.flatnonzero(a < 0))


@entry(71)
def trend(x):
    return spearman(x, np.arange(len(x)))


@entry(72)
def wilcoxon_wilcox(blocks, reps=9999, seed=0):
    a = st.rankdata(groups(blocks), axis=1)

    def f(x):
        return np.ptp(x.sum(0))

    totals = a.sum(0)
    return dict(
        mc(f(a), lambda r: f(r.permuted(a, axis=1)), reps, seed),
        differences=np.abs(np.subtract.outer(totals, totals)),
    )


@entry(73)
def friedman(blocks):
    return sp(st.friedmanchisquare(*groups(blocks).T))


@entry(74)
def concordance(blocks):
    a = groups(blocks)
    n, k = a.shape
    t = friedman(a)
    return result(t["statistic"] / (n * (k - 1)), t["p"], chi2=t["statistic"])


@entry(75)
def cdf_bins(x, cdf=st.norm.cdf, bins=5):
    u = arr(cdf(arr(x)))
    if np.any((u < 0) | (u > 1)):
        raise ValueError("Invalid CDF")
    return uniform_counts(np.histogram(u, bins, range=(0, 1))[0])


@entry(76)
def multinomial(cells):
    return independence(cells)


def components(x):
    a = groups(x)
    m = a.mean()
    r = a.mean(1) - m
    c = a.mean(0) - m
    return r, c, a - m - r[:, None] - c


@entry(77)
def nonadditivity(x):
    r, c, e = components(x)
    v = np.outer(r, c)
    ss = (e * v).sum() ** 2 / (v * v).sum()
    df = (len(r) - 1) * (len(c) - 1) - 1
    return F(ss * df / ((e * e).sum() - ss), 1, df)


def crossed(x, mixed):
    a = arr(x)
    i, j, n = a.shape
    if min(i, j, n) < 2:
        raise ValueError("Two levels and replication required")
    r, c, e = components(a.mean(2))
    h = (i - 1) * (j - 1)
    q = i * j * (n - 1)
    ab = n * (e * e).sum() / h
    res = a.var(2, ddof=1).mean()
    den, df = (ab, h) if mixed else (res, q)
    return dict(
        A=F(n * j * r.var(ddof=1) / den, i - 1, df),
        B=F(n * i * c.var(ddof=1) / den, j - 1, df),
        AB=F(ab / res, h, q),
    )


@entry(78)
def two_way(x):
    return crossed(x, False)


@entry(79)
def additive(x):
    r, c, e = components(x)
    i, j = len(r), len(c)
    df = (i - 1) * (j - 1)
    v = (e * e).sum() / df
    return dict(
        A=F(j * r.var(ddof=1) / v, i - 1, df), B=F(i * c.var(ddof=1) / v, j - 1, df)
    )


@entry(80)
def nested(x):
    a = arr(x)
    i, j, n = a.shape
    b = a.mean(2)
    v = n * b.var(1, ddof=1).mean()
    return dict(
        A=F(j * n * b.mean(1).var(ddof=1) / v, i - 1, i * (j - 1)),
        B_in_A=F(v / a.var(2, ddof=1).mean(), i * (j - 1), i * j * (n - 1)),
    )


@entry(81)
def regression(x, y):
    return F(slope(x, y)["statistic"] ** 2, 1, len(x) - 2)


@entry(82)
def lack_of_fit(x, y):
    x, y = arr(x), arr(y)
    a = st.linregress(x, y)
    sse = np.sum((y - a.intercept - a.slope * x) ** 2)
    levels = np.unique(x)
    k = len(levels)
    n = len(x)
    if not 2 < k < n:
        raise ValueError("At least three levels with replication required")
    pe = sum((x == i).sum() * y[x == i].var() for i in levels)
    return F(max(0, sse - pe) * (n - k) / ((k - 2) * pe), k - 2, n - k)


@entry(83)
def event_lag(a, b, lag=1):
    if len(a) != len(b) or not 0 < lag < len(a):
        raise ValueError("Invalid lag or lengths")
    x = binary(a)[:-lag]
    y = binary(b)[lag:]
    p = x.mean()
    q = y.mean()
    return z((y[x == 1].mean() - q) / np.sqrt(q * (1 - q) * (1 - p) / (len(x) * p)))


@entry(84)
def compare_logits(first, second):
    def f(a):
        w, x, y, t = arr(a).ravel()
        if min(w, x, y, t) <= 0:
            raise ValueError("Positive cells required")
        return np.log(w * t / (x * y))

    return z(
        (f(first) - f(second))
        / np.sqrt((1 / arr(first)).sum() + (1 / arr(second)).sum())
    )


@entry(85)
def multiple_regression(predictors, y):
    x = arr(predictors)
    y = arr(y)
    n, k = x.shape
    design = np.column_stack([np.ones(n), x])
    b, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != k + 1 or n <= rank:
        raise ValueError("Full rank with residual df required")
    rss = sum((y - design @ b) ** 2)
    return F((n * y.var() - rss) * (n - k - 1) / (k * rss), k, n - k - 1)


@entry(86)
def random_nested(x):
    a = arr(x)
    if a.ndim < 2 or min(a.shape) < 2:
        raise ValueError("Balanced factors and replicates required")
    ms = []
    df = []
    for j, n in enumerate(a.shape):
        means = a.mean(axis=tuple(range(j + 1, a.ndim)))
        ms.append(means.var(axis=j, ddof=1).mean() * np.prod(a.shape[j + 1 :]))
        df.append(int(np.prod(a.shape[:j])) * (n - 1))
    return {
        f"level_{i + 1}": F(ms[i] / ms[i + 1], df[i], df[i + 1])
        for i in range(len(ms) - 1)
    }


@entry(87)
def mixed_two_way(x):
    return crossed(x, True)


@entry(88)
def uniform_centre(x, centre=0):
    a = arr(x) - centre
    n = len(a)
    ratio = np.ptp(a) / (2 * max(abs(a)))
    return result(-2 * n * np.log(ratio), ratio ** (n - 1))


@entry(89)
def exponential_rate(x, rate0, greater=True):
    a = arr(x)
    if min(a) < 0 or rate0 <= 0:
        raise ValueError("Positive rate and nonnegative data required")
    v = 2 * rate0 * sum(a)
    return result(v, (st.chi2.cdf if greater else st.chi2.sf)(v, 2 * len(a)))


@entry(90)
def bernoulli_sprt(x, p0, p1, alpha=0.05, beta=0.1):
    return sequential_binary(x, p0, p1, alpha, beta)


@entry(91)
def normal_ratio_sprt(x, r0, r1, alpha=0.05, beta=0.1):
    # Under N(mu,sigma^2), P(X>0)=Phi(mu/sigma). Sign-only SPRT.
    a = arr(x)
    if np.any(a == 0):
        raise ValueError("Continuous nonzero observations required")
    return sequential_binary(a > 0, st.norm.cdf(r0), st.norm.cdf(r1), alpha, beta)


@entry(92)
def durbin_watson(residuals):
    a = arr(residuals)
    return result(sum(np.diff(a) ** 2) / (a @ a))


@entry(93)
def duckworth(x, y, reps=9999, seed=0):
    n, m = len(x), len(y)

    def f(v):
        a, b = v[:n], v[n:]
        return (
            sum(a < min(b))
            + sum(b > max(a))
            - int(3 + 4 * min(n, m) / 3 <= max(n, m) <= 2 * min(n, m))
        )

    a = np.r_[arr(x), arr(y)]
    return mc(f(a), lambda r: f(r.permutation(a)), reps, seed)


@entry(94)
def model_fit(counts, probabilities, estimated=0):
    p = arr(probabilities)
    if not np.isclose(sum(p), 1):
        raise ValueError("Probabilities must sum to one")
    return goodness(counts, p * sum(counts), estimated)


@entry(95)
def v_test(angles, direction=0):
    u = np.cos(arr(angles) - direction).sum() * np.sqrt(2 / len(angles))
    return result(u, st.norm.sf(u))


@entry(96)
def watson_one(angles, reps=9999, seed=0):
    n = len(angles)

    def f(u):
        d = np.sort(u) - (np.arange(n) + 0.5) / n
        return 1 / (12 * n) + n * d.var()

    return mc(
        f((arr(angles) % (2 * np.pi)) / (2 * np.pi)),
        lambda r: f(r.random(n)),
        reps,
        seed,
    )


@entry(97)
def watson_two(x, y, reps=9999, seed=0):
    a = np.r_[arr(x), arr(y)] % (2 * np.pi)
    if len(np.unique(a)) != len(a):
        raise ValueError("Distinct angles required")
    n, m = len(x), len(y)

    def f(v):
        return n * m / (n + m) * np.cumsum(np.where(v, 1 / n, -1 / m)).var()

    labels = np.argsort(a) < n
    return mc(f(labels), lambda r: f(r.permutation(labels)), reps, seed)


def lengths(g):
    a = [arr(x) for x in g]
    n = np.array([len(x) for x in a])
    r = np.array([np.exp(1j * x).sum() for x in a])
    return n, np.abs(r), abs(r.sum())


def concentration(v):
    return brentq(lambda k: i1e(k) / i0e(k) - v, 0, 1e8)


@entry(98)
def watson_williams(x, y):
    n, r, total = lengths([x, y])
    N = sum(n)
    s = sum(r)
    k = concentration(s / N)
    if k < 2:
        raise ValueError("Insufficient concentration")
    return dict(
        F((1 - 3 / (8 * k)) * (N - 2) * (s - total) / (N - s), 1, N - 2), kappa=k
    )


@entry(99)
def mardia_watson_wheeler(g):
    a = [arr(x) for x in g]
    v = np.concatenate(a) % (2 * np.pi)
    if len(np.unique(v)) != len(v):
        raise ValueError("Distinct angles required")
    ranks = 2 * np.pi * st.rankdata(v) / len(v)
    n, r, _ = lengths(np.split(ranks, np.cumsum(list(map(len, a)))[:-1]))
    return chi(2 * sum(r * r / n), 2 * (len(g) - 1))


@entry(100)
def harrison_kanji_gadsden(g, beta=1.0):
    n, r, total = lengths(g)
    q = len(g)
    N = sum(n)
    k = concentration(total / N)
    if k < 2 or beta <= 0:
        raise ValueError("High concentration and positive correction required")
    s = sum(r * r / n)
    return dict(
        F(beta * (N - q) * (s - total**2 / N) / ((q - 1) * (N - s)), q - 1, N - q),
        kappa=k,
        beta=beta,
    )
