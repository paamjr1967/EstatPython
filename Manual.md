# EstatPython 0.1.0 — Quick user manual

EstatPython provides a small standalone module and an experimental catalogue
of 100 numbered statistical procedures. The catalogue follows Kanji's
*100 Statistical Tests* (3rd edition). The [function index](README.md#function-index)
lists each call and documents adaptations.

## 1. Set up the project

Install Python 3.12 and open PowerShell in the directory containing
`estatpython.py`. Run the following commands once.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest
```

The last command should report 106 successful checks. Start an interactive
session with `.\.venv\Scripts\python`. On macOS or Linux, use
`.venv/bin/python` for the virtual environment interpreter.

## 2. Compare two classifiers on the same cases

Use one unique identifier per independent case. Encode a correct prediction
as 1 and an incorrect prediction as 0. Both mappings must contain the same
keys. Check for duplicates before creating the mappings.

```python
import estatpython as ep

a = {"p1": 1, "p2": 1, "p3": 0, "p4": 0}
b = {"p3": 1, "p2": 0, "p1": 1, "p4": 0}
print(ep.paired(a, b).counts)  # (1, 1, 1, 1)
```

If the counts are already known, pass them in this order: both correct,
only A correct, only B correct, both incorrect.

```python
r = ep.mcnemar(70, 10, 2, 18)
print(r.estimate, r.p)  # 0.08 0.03857421875
```

A scores eight percentage points higher. The exact two-sided test uses the
12 disagreements. At a prespecified 5% level, the result rejects equal
marginal accuracy for this single comparison. The p-value does not measure
the size or practical importance of the difference.

## 3. Select another procedure

For independent groups, supply successes and failures for each group.
For a one-sample t-test, supply the sample and the hypothesised mean.

```python
import catalogue as cat

print(ep.fisher(4, 0, 0, 4).p)  # 0.02857142857142857
t = cat.run(7, [1, 2, 4, 7], 3)
print(t["statistic"], t["p"])
print(cat.TESTS[7].__name__)  # student
```

The core uses attributes such as `r.p`. The catalogue uses dictionary keys.
A multi-effect model returns a dictionary per effect. A sequential procedure
returns a decision and stopping time. A missing probability (`None`) is not zero.

## 4. Record and check the analysis

For a prespecified family of tests, apply `ep.holm([0.04, 0.01, 0.03])`.
The adjusted values are 0.06, 0.03 and 0.06 in the original order.
Record the software version, data exclusions, alternative hypothesis,
random seed and number of simulations. Use radians for circular observations.

An unmatched identifier raises a ValueError. Correct the source data before
retrying. For an import error, check the current directory and the active
Python interpreter. The examples test execution. Validate any specialised
procedure against an independent reference before using it for research.
