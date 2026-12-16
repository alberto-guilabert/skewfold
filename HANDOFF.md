# Local research handoff

Branch `research/volcal-audit` starts from `feat/rough-heston` at `e58c12e`. This clone is independent of the original checkout. No push or merge has been performed. Keep the source reference and all market workbooks private.

## What is verified

- 623 parameterized cases completed with zero failures using a temporary offline Python dispatcher. It executed the test functions, fixtures, exception checks and monkeypatches. This was not a pytest invocation. The Python 3.10 environment lacked pytest, and PyPI DNS failed even with approved network access.
- All README research commands ran. Saved outputs include 120 quotes, 36 free fits, 144 conditional fits, seven figures, seven timing samples per benchmark and the historical and local-source comparisons. Recreate the plots with `python -m research.figures`. Use `python -m research.summarize` to check the recovery grid.
- The [audit](docs/audit.md) maps equations, conventions, corrections and limitations. See [results](research/results/) for full numerical detail.

## Next session

1. In a clean network-enabled environment run `python -m pip install -e '.[dev]'` and `python -m pytest -q`. Check wheel installation and repeat on NumPy 2. Run Ruff and review formatting. The environment warnings seen locally came from PyArrow hardware queries and one rejected SABR trial.
2. Resolve the Table 1 parameter discrepancy against the authors' exact input values and contour settings. Keep both current runs. Revisit small time values near intrinsic, order-6 conditioning and long-dated positive correlation. Fixed-grid convergence and admissibility outside the stock strip remain empirical.
3. Before publication, confirm rights to the complete Git history and select a project license. Recheck the source of historical images and data. The current tip includes synthetic computations only. Treat the local bundle as private because it carries history.
4. The fitted H of 0.49 on the mixture sits at its imposed boundary. Validation on licensed market quotes and broader uncertainty estimates are future work. The existing three seeds do not support statistical confidence intervals.
