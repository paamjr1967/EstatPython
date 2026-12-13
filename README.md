# EstatPython 0.1.0

[Quick user manual](Manual.md)

A Python toolkit for hypothesis testing. The experimental catalogue follows
the numbering of G. K. Kanji, *100 Statistical Tests*, third edition, SAGE,
2006. It includes adaptations described below. It is not a certified reference
implementation. The independent core, estatpython.py, uses only the standard
library. The full catalogue requires NumPy and SciPy. MIT license.

## Quick start (Windows PowerShell, Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest -v
.\.venv\Scripts\python -c "import catalogue as c; print(c.run(7, [1, 2, 4, 7], 3))"
```

Run these commands from the folder containing catalogue.py. On Linux or macOS,
replace the Windows interpreter path with .venv/bin/python. Tested on CPython
3.12.14 for Windows. Run only the standalone core with
`python -m unittest test_estatpython`. Use test_catalogue.examples()[i] for a
fully specified example input tuple for number i.

## Reproduce the examples

```python
import estatpython as ep

print(ep.z_mean(4.6, 9, 1, 4))
print(ep.z_mean(4.6, 9, 1, 4, "greater"))
print(ep.sign([1] * 7 + [-1, 0]))
print(ep.fisher(4, 0, 0, 4))
print(ep.paired({"a": 1, "b": 0}, {"b": 0, "a": 1}))
p = []
for i in range(21):
    result = ep.mcnemar(72 - i, 8 + i, i, 20 - i)
    print(8 + 2 * i, result)
    p.append(result.p)
print(ep.holm([p[0], p[2], p[4]]))
```

## Design and interpretation

Every test returns a named tuple (method, alternative, counts, estimate,
statistic, p). The default is "two-sided". "greater" favors A, positive
differences or a mean above the null. "less" reverses the direction.
Choose the alternative before inspecting outcomes. Preserve the function
arguments, identifiers, exclusions and analysis plan separately.

- z_mean(mean, n, sigma, null=0): independent normal observations with
  known population standard deviation. Returns mean minus null and z.
- sign(differences): independent paired differences. Counts positive,
  negative and zero differences. Tests equal signs conditional on nonzero
  differences. Returns positive fraction and count. All ties raise ValueError.
- paired(A, B): supply mappings from the same unique identifiers to binary
  outcomes. Check uniqueness before constructing dictionaries. Missing
  identifiers or nonbinary values raise ValueError.
- mcnemar(a,b,c,d): independent pairs, ordered as both successes, A only,
  B only, both failures. Returns difference in success proportions and b.
  No discordance yields p=1 by convention. The exact sign and McNemar tests
  double the smaller inclusive binomial tail, capped at one.
- fisher(a,b,c,d): independent groups, rows (a,b) and (c,d) in success,
  failure order. Returns risk difference and a. Conditional on the margins,
  the two-sided test sums tables no more probable than the observed table.
- holm(values): adjust a prespecified family of valid p-values. The list
  retains the original order. Do not include alternative encodings of one
  data set as separate research hypotheses.

Use nonnegative built-in integer counts. Exact tests enumerate integer
weights and return floating-point probabilities. Extreme tails can underflow.
Designed for small tables. There is no automatic handling of clusters,
missing data, selection bias or repeated looks.

## Verification and support

The test suite compares all discordance splits through 12 discordant
pairs against direct binary sequence enumeration and checks known examples,
invalid data and identifier alignment. Report problems with the Python
version, minimal synthetic inputs and expected output via repository issues.
See Licence.txt for redistribution terms.

## Experimental catalogue

```python
import catalogue as c
from test_catalogue import examples

print(c.run(39, [[4, 0], [0, 4]]))
print(c.run(100, *examples()[100]))
print(c.welch([1, 3, 2], [4, 2, 6]))
```

A call returns a dictionary with statistic and p or several such dictionaries
indexed by effect. For classifications, sequential decisions and Durbin-Watson,
p is None. Array outputs preserve comparison order. Input checks are partial.
Supply finite, nondegenerate data, valid probabilities, positive scales,
adequate sample sizes, full rank designs and nonempty margins. Inspect assumptions
before interpreting any result. Do not use smoke tests as evidence of calibration.

- x and y are vectors unless a matrix is indicated. sigma denotes standard
  deviation, var0 variance. g contains groups as rows. Use equal sizes unless
  the underlying SciPy function accepts unequal groups. A control is first.
  cells are frequency tables. Paired 2 by 2 order is as above.
- 9 uses Welch. 17 uses the equivalent correlation of sums and differences.
  18 uses rows of cases, columns of variables. 19 compares a sample mean
  vector with rows of centres by absolute projected distance (zero-based label).
  20 uses the joint asymptotic cumulant statistic. 21 tests a prespecified end.
  23 is the normal approximation, separate from exact ep.mcnemar.
  24 uses the upper variance tail. 25 assumes equal exposure. 26 returns
  two F tests for balanced groups. 27 tests one planned contrast.
- For functions with reps and seed, the implementation replaces critical-value
  tables with simulated null samples (21, 29, 32–34, 96) or permutations
  (55–57, 63–69, 72, 93, 97). The default uses 9,999 replicates with
  seed 0, plus-one tail counts and doubled smaller tails for 33 and 63–69.
  55, 57 and 72 use global maxima. 57 centres U against the shared control.
  Different conventions can change probabilities. 35 defaults to a specified
  standard normal distribution. 42 uses subjects by binary conditions.
  50–51 exclude median ties. 53 and 68 require distinct observations.
- 60–62 and 90 use Wald boundaries. 91 uses a sign-only SPRT for a normal
  mean/SD ratio via the positive-sign probability. It loses magnitude information.
  70 uses nonzero signed values. 72–74 use blocks or judges by treatments.
  75 bins a fully specified continuous CDF on [0,1]. 77 and 79 use one
  observation per cell. 78 and 87 expect A by B by replicate, with B random
  for 87 and both effects compared with interaction. 80 and 86 use balanced
  nested random factors, last axis replicates. 82 requires repeated x levels.
  83 estimates margins on aligned binary sequences. 84 requires positive cells.
  85 accepts a predictor matrix without an intercept. 88 uses the exact
  conditional uniform range law given the maximum absolute deviation.
  89 uses a rate parameter. 92 reports only the diagnostic statistic.
  93 tests whether x tends lower than y. 94 uses expected probabilities.
- 95–100 take radians. 96 tests circular uniformity. 97 and 99 require distinct
  pooled directions. 98 follows the book's concentration correction. 100 uses
  the high-concentration one-way squared resultant form with beta=1 by default
  (uncorrected); supply a justified finite-concentration multiplier if needed.
  These approximations require particular care with small or dispersed samples.

## Function index

No. | Python call
--- | ---
1 | `normal_mean(x, sigma, mu=0)`
2 | `normal_equal(x, y, sigma)`
3 | `normal_unequal(x, y, sigma_x, sigma_y)`
4 | `proportion(k, n, p0)`
5 | `proportions(k, n, h, m)`
6 | `poisson_rates(k, h, t=1, u=1)`
7 | `student(x, mu=0)`
8 | `pooled(x, y)`
9 | `welch(x, y)`
10 | `paired_t(x, y)`
11 | `slope(x, y)`
12 | `correlation(x, y)`
13 | `fisher_z(r, n, rho=0)`
14 | `correlations(r, n, s, m)`
15 | `variance(x, var0)`
16 | `variance_ratio(x, y)`
17 | `paired_variances(x, y)`
18 | `hotelling(x, y)`
19 | `discriminant(sample, centres, weights)`
20 | `cumulants(x)`
21 | `dixon(x, upper=False, reps=9999, seed=0)`
22 | `anova(g)`
23 | `paired_proportions(cells)`
24 | `variance_upper(x, var0)`
25 | `poisson_counts(k, h)`
26 | `overall_mean(g, mu=0)`
27 | `contrast(g, weights)`
28 | `tukey(g)`
29 | `link_wallace(g, reps=9999, seed=0)`
30 | `dunnett(g, seed=0)`
31 | `bartlett(g)`
32 | `hartley(g, reps=9999, seed=0)`
33 | `range_sd(x, reps=9999, seed=0)`
34 | `cochran_c(g, reps=9999, seed=0)`
35 | `ks_one(x, cdf='norm')`
36 | `ks_two(x, y)`
37 | `goodness(counts, expected, ddof=0)`
38 | `uniform_counts(counts)`
39 | `fisher_exact(cells)`
40 | `yates(cells)`
41 | `k_by_two(cells)`
42 | `cochran_q(x)`
43 | `two_by_k(cells)`
44 | `independence(cells)`
45 | `one_sign(x, median=0)`
46 | `paired_sign(x, y)`
47 | `signed_rank(x, centre=0)`
48 | `paired_signed_rank(x, y)`
49 | `inversion(x, y)`
50 | `median_two(x, y)`
51 | `median_k(g)`
52 | `rank_sum(x, y)`
53 | `siegel_tukey(x, y)`
54 | `kruskal(g)`
55 | `rank_range(g, reps=9999, seed=0)`
56 | `rank_max(g, reps=9999, seed=0)`
57 | `steel(g, reps=9999, seed=0)`
58 | `spearman(x, y)`
59 | `kendall(x, y)`
60 | `sequential_mean(x, mu0, mu1, sigma, alpha=0.05, beta=0.1)`
61 | `sequential_sd(x, s0, s1, mu=0, alpha=0.05, beta=0.1)`
62 | `sequential_binary(x, p0, p1, alpha=0.05, beta=0.1)`
63 | `adjacency(x, reps=9999, seed=0)`
64 | `serial(x, reps=9999, seed=0)`
65 | `turning_points(x, reps=9999, seed=0)`
66 | `increase_count(x, reps=9999, seed=0)`
67 | `difference_runs(x, reps=9999, seed=0)`
68 | `pooled_runs(x, y, reps=9999, seed=0)`
69 | `median_runs(x, reps=9999, seed=0)`
70 | `sign_positions(x)`
71 | `trend(x)`
72 | `wilcoxon_wilcox(blocks, reps=9999, seed=0)`
73 | `friedman(blocks)`
74 | `concordance(blocks)`
75 | `cdf_bins(x, cdf=scipy.stats.norm.cdf, bins=5)`
76 | `multinomial(cells)`
77 | `nonadditivity(x)`
78 | `two_way(x)`
79 | `additive(x)`
80 | `nested(x)`
81 | `regression(x, y)`
82 | `lack_of_fit(x, y)`
83 | `event_lag(a, b, lag=1)`
84 | `compare_logits(first, second)`
85 | `multiple_regression(predictors, y)`
86 | `random_nested(x)`
87 | `mixed_two_way(x)`
88 | `uniform_centre(x, centre=0)`
89 | `exponential_rate(x, rate0, greater=True)`
90 | `bernoulli_sprt(x, p0, p1, alpha=0.05, beta=0.1)`
91 | `normal_ratio_sprt(x, r0, r1, alpha=0.05, beta=0.1)`
92 | `durbin_watson(residuals)`
93 | `duckworth(x, y, reps=9999, seed=0)`
94 | `model_fit(counts, probabilities, estimated=0)`
95 | `v_test(angles, direction=0)`
96 | `watson_one(angles, reps=9999, seed=0)`
97 | `watson_two(x, y, reps=9999, seed=0)`
98 | `watson_williams(x, y)`
99 | `mardia_watson_wheeler(g)`
100 | `harrison_kanji_gadsden(g, beta=1.0)`

